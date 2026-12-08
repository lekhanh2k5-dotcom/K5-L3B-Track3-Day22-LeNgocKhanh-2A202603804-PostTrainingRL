"""S3 · Verifier cho đầu ra JSON có đúng một trường `net_quantity`.

Hợp đồng (chặt như C1, nhưng cho đầu ra máy đọc):
  - Toàn bộ completion (sau khi bỏ whitespace hai đầu) là đúng một JSON object.
  - Object chỉ có một khóa `net_quantity`; không khóa trùng ở bất kỳ cấp nào.
  - Giá trị là số nguyên JSON thật: không phải bool (`true` là int trong Python),
    không phải float (`12.0`), không phải chuỗi (`"12"`), không NaN/Infinity.
  - Completion bị cắt (truncated) luôn nhận 0.
Chỉ dùng thư viện chuẩn.
"""

import json
import re

_CANONICAL = re.compile(r"(?:0|-?[1-9][0-9]*)")


class _Reject(ValueError):
    """Đầu ra vi phạm hợp đồng JSON."""


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("Khóa JSON bị trùng")
    return dict(pairs)


def _no_constant(name):
    raise _Reject(f"Hằng số JSON không hợp lệ: {name}")


def parse_net_quantity(text: str) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicate_keys, parse_constant=_no_constant)
    except (ValueError, RecursionError):  # gồm JSONDecodeError và _Reject
        return None
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if type(value) is not int:  # loại bool, float, str, None, list...
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 khi JSON đúng hợp đồng và net_quantity bằng answer (số nguyên chuẩn C0)."""
    if type(truncated) is not bool or truncated:
        return 0.0
    if not isinstance(answer, str) or _CANONICAL.fullmatch(answer) is None:
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
