import re
import time
import logging
import threading
from collections import deque
from typing import Dict, Optional, Tuple

logger = logging.getLogger("enhanced_medical_chatbot")

# Mã phiên hợp lệ: chữ, số, gạch dưới/ngang, 8-64 ký tự (frontend sinh "session_<ms>_<rand>").
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{8,64}$")


class _Message:
    __slots__ = ("role", "content")

    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content


class SessionMemoryManager:
    """
    Bộ nhớ hội thoại theo phiên (mỗi session_id một bộ nhớ riêng).

    - KHÔNG có phiên chung: thiếu/sai định dạng session_id => coi là yêu cầu không trạng thái
      (không đọc, không ghi nhớ), nên hai người dùng không bao giờ thấy lịch sử của nhau.
    - TTL dọn phiên không hoạt động; giới hạn tổng số phiên (đẩy phiên cũ nhất ra) để không tràn RAM.
    - Có khoá luồng vì Flask chạy đa luồng.
    """

    def __init__(self, ttl_seconds: int = 7200, k: int = 6, max_sessions: int = 2000):
        self.ttl_seconds = ttl_seconds
        self.k = k
        self.max_sessions = max_sessions
        self.sessions: Dict[str, Dict] = {}
        self._lock = threading.RLock()

    # ---- nội bộ -----------------------------------------------------------
    @staticmethod
    def normalize_id(session_id: Optional[str]) -> Optional[str]:
        """Trả về mã phiên hợp lệ, hoặc None nếu không dùng được (=> không trạng thái)."""
        if not isinstance(session_id, str):
            return None
        sid = session_id.strip()
        # "default_session" là mã dùng chung của phiên bản cũ: từ chối để không ai dùng chung bộ nhớ
        return sid if SESSION_ID_RE.match(sid) and sid != "default_session" else None

    def _touch(self, sid: str) -> Dict:
        now = time.time()
        self._cleanup_expired(now)
        sess = self.sessions.get(sid)
        if sess is None:
            if len(self.sessions) >= self.max_sessions:
                oldest = min(self.sessions, key=lambda s: self.sessions[s]["last_active"])
                del self.sessions[oldest]
                logger.warning("Session limit reached, evicted oldest session")
            sess = {"messages": deque(maxlen=self.k * 2), "last_active": now}
            self.sessions[sid] = sess
        else:
            sess["last_active"] = now
        return sess

    def _cleanup_expired(self, current_time: float):
        expired = [s for s, d in self.sessions.items() if current_time - d["last_active"] > self.ttl_seconds]
        for s in expired:
            del self.sessions[s]

    # ---- hội thoại --------------------------------------------------------
    def get_chat_history_str(self, session_id: Optional[str] = None) -> str:
        sid = self.normalize_id(session_id)
        if not sid:
            return ""
        with self._lock:
            sess = self._touch(sid)
            return "".join(f"{m.role}: {m.content}\n" for m in sess["messages"])

    def add_user_message(self, session_id: Optional[str], message: str):
        self._add(session_id, "Human", message)

    def add_ai_message(self, session_id: Optional[str], message: str):
        self._add(session_id, "Assistant", message)

    def _add(self, session_id: Optional[str], role: str, message: str):
        sid = self.normalize_id(session_id)
        if not sid:
            return
        with self._lock:
            self._touch(sid)["messages"].append(_Message(role, message))

    def message_count(self, session_id: Optional[str]) -> int:
        sid = self.normalize_id(session_id)
        with self._lock:
            return len(self.sessions[sid]["messages"]) if sid and sid in self.sessions else 0

    # ---- vị trí / bác sĩ đang trao đổi -----------------------------------
    def set_location(self, session_id: Optional[str], location: str, province: Optional[str] = None, district: Optional[str] = None):
        sid = self.normalize_id(session_id)
        if not sid or not (location and location.strip()):
            return
        with self._lock:
            sess = self._touch(sid)
            sess["location"] = location.strip()
            if province:
                sess["province"] = province.strip()
            if district:
                sess["district"] = district.strip()

    def get_location(self, session_id: Optional[str]) -> Optional[str]:
        return self.get_location_details(session_id)[0]

    def get_location_details(self, session_id: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        sid = self.normalize_id(session_id)
        with self._lock:
            sess = self.sessions.get(sid) if sid else None
            if not sess:
                return (None, None, None)
            return (sess.get("location"), sess.get("province"), sess.get("district"))

    def set_last_doctor(self, session_id: Optional[str], doctor_info: Dict):
        sid = self.normalize_id(session_id)
        if not sid:
            return
        with self._lock:
            self._touch(sid)["last_doctor"] = doctor_info

    def get_last_doctor(self, session_id: Optional[str]) -> Optional[Dict]:
        sid = self.normalize_id(session_id)
        with self._lock:
            sess = self.sessions.get(sid) if sid else None
            return sess.get("last_doctor") if sess else None

    def clear_session(self, session_id: Optional[str]):
        sid = self.normalize_id(session_id)
        if not sid:
            return
        with self._lock:
            if self.sessions.pop(sid, None) is not None:
                logger.info("Cleared session memory")
