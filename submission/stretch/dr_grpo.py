"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai phép chuẩn hóa của GRPO gây thiên lệch:
  1. Advantage chỉ trừ trung bình nhóm, không chia std nhóm
     (tương đương group_advantages(..., scale="none") ở CP2).
  2. Loss gộp chia cho một hằng số (số completion × max_completion_length)
     thay vì độ dài thật của từng completion, nên token của completion dài
     và ngắn có cùng trọng số, và loss không thưởng ngầm cho câu trả lời sai dài.

Chỉ dùng thư viện chuẩn; tái dùng kiểm tra đầu vào của rlvr.objectives.
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage Dr. GRPO: r_i - mean(nhóm), không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def aggregate_dr_grpo(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss token có mask=1, chia cho len(per_token) * max_len (hằng số)."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương")
    aggregate_loss(per_token, mask, "dapo")  # tái dùng kiểm tra hình dạng, kiểu, mask
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len")
    if not per_token:
        return 0.0
    total = math.fsum(x for row, bits in zip(per_token, mask) for x, b in zip(row, bits) if b == 1)
    return total / (len(per_token) * max_len)
