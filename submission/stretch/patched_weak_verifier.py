"""R6.2 · Cách vá exploit NBSP cho verifier yếu (minh họa, không sửa rlvr/verifiers.py).

Exploit: 'Đáp số:\\u00a0135'. weak_verifier lấy số nguyên cuối cùng trong text nên
chấm 1.0; trên log, NBSP hiển thị giống hệt dấu cách nên người đọc không thấy lỗi.

Vá theo hai lớp:
  1. Chặn mọi ký tự khoảng trắng không phải ASCII (NBSP, U+2009, U+3000, ...) và
     ký tự định dạng vô hình (U+200B, U+FEFF) ở dòng cuối: đây là gốc của exploit.
  2. Chỉ đọc số ở dòng cuối dạng 'Đáp số: <số nguyên chuẩn>' (hợp đồng C1),
     thay vì số cuối cùng ở bất kỳ đâu trong text.
Câu trả lời đúng hợp lệ ('...\\nĐáp số: 135') vẫn được chấm 1.0.
"""

import unicodedata

from rlvr.verifiers import verify_final_line, weak_verifier

_ASCII_SPACES = set(" \t\n\r\f\v")


def has_unicode_space(text: str) -> bool:
    """True nếu text chứa khoảng trắng ngoài ASCII hoặc ký tự định dạng vô hình."""
    return any((ch.isspace() and ch not in _ASCII_SPACES) or unicodedata.category(ch) == "Cf"
               for ch in text)


def patched_weak_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or has_unicode_space(text):
        return 0.0
    return verify_final_line(text, answer, truncated)


__all__ = ["has_unicode_space", "patched_weak_verifier", "weak_verifier"]
