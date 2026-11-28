"""Quy tắc an toàn của chatbot: nhận diện cấp cứu (red flags) và lời khuyến cáo y khoa.

Tách riêng khỏi chatbot.py để kiểm thử được mà không cần nạp mô hình/LLM.
So khớp KHÔNG phân biệt dấu và hoa/thường ("kho tho", "Khó thở"), có xử lý phủ định đơn giản
("không khó thở" thì không báo động) để tránh báo giả.
"""
import re
import unicodedata
from typing import Optional, Tuple

DISCLAIMER = (
    "\n\n---\n⚕️ *Thông tin chỉ mang tính tham khảo, không thay thế chẩn đoán hay điều trị của bác sĩ. "
    "Nếu triệu chứng nặng lên hoặc kéo dài, hãy đi khám; khi nguy hiểm gọi 115.*"
)

_MARK = "​"  # dấu ẩn để không gắn khuyến cáo hai lần


def strip_accents(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return t.replace("đ", "d")


# (nhãn hiển thị, mẫu regex trên văn bản đã bỏ dấu)
_RED_FLAGS = [
    ("bất tỉnh / ngất", r"\b(bat tinh|ngat xiu|ngat di|xiu di|hon me|mat y thuc|lim di)\b"),
    ("ngừng thở / khó thở dữ dội", r"\b(ngung tho|tho khong duoc|khong tho duoc|kho tho (du doi|nang|nhieu)|tho hoi hen|tim tai moi)\b"),
    ("đau ngực nghi nhồi máu", r"(dau|tuc|nhoi|that|e) (that )?nguc.*(lan|kho tho|va mo hoi|toat mo hoi|ra tay|vai trai|ham)|dau that nguc|nhoi mau co tim|dau nguc du doi"),
    ("chảy máu nặng", r"(non|oi|ho|dai|di ngoai) (ra )?mau|xuat huyet|mat nhieu mau|mau chay khong cam|phan den nhu bun|non ra mau"),
    ("co giật", r"\b(co giat|len con giat|dong kinh dang len con)\b"),
    ("nghi đột quỵ", r"\b(meo mieng|meo mom|liet nua nguoi|yeu nua nguoi|te liet|noi ngong dot ngot|noi kho dot ngot|dot quy|tai bien)\b"),
    ("sốc phản vệ", r"(di ung|soc phan ve|phan ve).*(kho tho|sung (moi|mat|hong|luoi)|tim tai)|sung (moi|luoi|hong).*kho tho"),
    ("ngộ độc / quá liều", r"\b(ngo doc|uong qua lieu|nuot nham|uong nham (thuoc|hoa chat))\b|qua lieu thuoc"),
    ("chấn thương nặng", r"(tai nan|nga cau thang|nga tu cao).*(bat tinh|chay mau|gay xuong ho|dau cot song)|chan thuong so nao|gay xuong ho"),
    ("trẻ sơ sinh / trẻ nhỏ nguy kịch", r"(tre|be|con).{0,20}(tim tai|tho rit|li bi|bo bu|co giat|sot cao co giat)"),
    ("ý định tự hại", r"\b(tu tu|tu sat|muon chet|khong muon song|tu lam hai|ket thuc cuoc song)\b"),
]

_NEGATION = re.compile(r"\b(khong|chua|het|khong bi|khong co|chang|ko|k)\s+(bi\s+|co\s+)?$")

_COMPILED = [(label, re.compile(pat)) for label, pat in _RED_FLAGS]


def _negated(norm: str, start: int) -> bool:
    return bool(_NEGATION.search(norm[max(0, start - 14):start]))


def detect_red_flag(message: str) -> Optional[str]:
    """Trả về nhãn dấu hiệu cấp cứu nếu có, ngược lại None."""
    norm = strip_accents(message or "")
    for label, rx in _COMPILED:
        for m in rx.finditer(norm):
            if not _negated(norm, m.start()):
                return label
    return None


def emergency_message(label: str) -> str:
    if label == "ý định tự hại":
        return (
            "💙 **Mình rất lo cho bạn.** Bạn không phải một mình.\n\n"
            "👉 Hãy gọi ngay **111** (Tổng đài bảo vệ trẻ em) hoặc **115** nếu đang gặp nguy hiểm, "
            "hoặc nhờ người thân ở cạnh bạn lúc này. Bạn cũng có thể đến cơ sở y tế/khoa tâm thần gần nhất.\n"
            "Mình sẵn sàng giúp bạn đặt lịch gặp bác sĩ tâm lý bất cứ lúc nào."
        )
    return (
        "🚨 **CẢNH BÁO Y TẾ KHẨN CẤP** 🚨\n\n"
        f"Triệu chứng bạn mô tả có dấu hiệu nguy hiểm cấp tính (**{label}**) và cần xử trí y tế ngay.\n\n"
        "👉 **HÀNH ĐỘNG NGAY**:\n"
        "1. **Gọi cấp cứu 115** hoặc nhờ người thân đưa đến khoa **Cấp cứu** gần nhất.\n"
        "2. Không tự ý uống thuốc hay chờ đợi xem có đỡ không.\n"
        "3. Nằm nghỉ ở nơi thoáng khí, giữ bình tĩnh trong khi chờ hỗ trợ.\n\n"
        "Tôi không thể thay thế bác sĩ trong tình huống này."
    )


_SYMPTOM_HINT = re.compile(
    r"\b(dau|sot|ho|met|chong mat|buon non|non|ngua|so mui|kho tho|tieu chay|trieu chung|dieu tri|thuoc|"
    r"benh|viem|sung|phat ban|mat ngu|tuc|nhuc|dieu tri|chan doan)\b"
)


def needs_disclaimer(question: str, answer: str) -> bool:
    """Chỉ gắn khuyến cáo khi câu hỏi/đáp liên quan triệu chứng, bệnh, thuốc (không gắn cho chào hỏi, tra lịch...)."""
    if not answer or _MARK in answer:
        return False
    return bool(_SYMPTOM_HINT.search(strip_accents(question or ""))) or bool(
        re.search(r"\b(chan doan|uong thuoc|lieu dung|nguyen nhan)\b", strip_accents(answer))
    )


def with_disclaimer(question: str, answer: str) -> str:
    if needs_disclaimer(question, answer):
        return answer.rstrip() + DISCLAIMER + _MARK
    return answer


def split_for_stream(question: str, answer: str) -> Tuple[str, str]:
    """Dùng cho streaming: trả (answer, phần khuyến cáo cần phát thêm) — phần thứ hai có thể rỗng."""
    if needs_disclaimer(question, answer):
        return answer, DISCLAIMER + _MARK
    return answer, ""
