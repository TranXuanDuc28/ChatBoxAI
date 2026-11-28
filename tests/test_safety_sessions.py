"""Chạy: python -m unittest discover -s tests -v   (không cần Flask/LLM/mô hình)."""
import os, sys, threading, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.safety import detect_red_flag, emergency_message, with_disclaimer, split_for_stream, DISCLAIMER
from core.memory.session_manager import SessionMemoryManager


class RedFlags(unittest.TestCase):
    def test_nhan_dien(self):
        for msg in ["Tôi bị đau ngực lan ra tay trái", "bố tôi bất tỉnh rồi", "con tôi co giật", "kho tho du doi",
                    "bị méo miệng, nói khó đột ngột", "nôn ra máu", "uống quá liều thuốc ngủ", "tôi muốn tự tử",
                    "đau thắt ngực dữ dội", "bé tím tái, thở rít"]:
            self.assertIsNotNone(detect_red_flag(msg), msg)

    def test_khong_bao_dong_gia(self):
        for msg in ["Tôi bị đau đầu nhẹ", "không bị khó thở, chỉ ho khan", "đặt lịch khám tim mạch", "xin chào",
                    "tôi chưa bị ngất lần nào", "ho có đờm 3 ngày"]:
            self.assertIsNone(detect_red_flag(msg), msg)

    def test_tu_hai_khac_loi_canh_bao(self):
        self.assertNotIn("115", emergency_message("ý định tự hại").split("111")[0])
        self.assertIn("115", emergency_message("co giật"))


class Disclaimer(unittest.TestCase):
    def test_gan_khi_hoi_trieu_chung(self):
        out = with_disclaimer("tôi bị sốt 3 ngày", "Bạn nên nghỉ ngơi.")
        self.assertIn("không thay thế", out)
        self.assertEqual(with_disclaimer("tôi bị sốt", out), out)  # không gắn hai lần

    def test_khong_gan_khi_tra_lich(self):
        self.assertEqual(with_disclaimer("lịch khám bác sĩ An ngày mai", "Bác sĩ An khám 8h."), "Bác sĩ An khám 8h.")

    def test_stream(self):
        ans, tail = split_for_stream("đau đầu quá", "Uống nước.")
        self.assertEqual(ans, "Uống nước.")
        self.assertTrue(tail.startswith(DISCLAIMER))


class Sessions(unittest.TestCase):
    def test_phien_tach_biet(self):
        m = SessionMemoryManager()
        m.add_user_message("session_aaaaaaaa", "xin chào A")
        m.add_user_message("session_bbbbbbbb", "xin chào B")
        self.assertIn("A", m.get_chat_history_str("session_aaaaaaaa"))
        self.assertNotIn("A", m.get_chat_history_str("session_bbbbbbbb"))

    def test_khong_co_phien_chung(self):
        m = SessionMemoryManager()
        for sid in [None, "", "   ", "default_session", "x", "a b c d e f g h", 123]:
            m.add_user_message(sid, "bí mật")
            self.assertEqual(m.get_chat_history_str(sid), "", sid)
            m.set_location(sid, "Hà Nội")
            self.assertEqual(m.get_location_details(sid), (None, None, None))
        self.assertEqual(len(m.sessions), 0)

    def test_gioi_han_cua_so_ttl_va_so_phien(self):
        m = SessionMemoryManager(k=2, max_sessions=3)
        for i in range(10):
            m.add_user_message("session_win1", f"m{i}")
        self.assertEqual(m.get_chat_history_str("session_win1").count("\n"), 4)
        for i in range(5):
            m.add_user_message(f"session_n{i:04d}", "x")
        self.assertLessEqual(len(m.sessions), 3)
        t = SessionMemoryManager(ttl_seconds=-1)
        t.add_user_message("session_ttl01", "x")
        t._cleanup_expired(__import__("time").time() + 1)
        self.assertEqual(len(t.sessions), 0)

    def test_clear_va_dong_thoi(self):
        m = SessionMemoryManager()
        def work(i):
            for j in range(50):
                m.add_user_message(f"session_t{i:04d}", f"{j}")
        ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(len(m.sessions), 8)
        m.clear_session("session_t0000")
        self.assertEqual(m.get_chat_history_str("session_t0000"), "")


if __name__ == "__main__":
    unittest.main()
