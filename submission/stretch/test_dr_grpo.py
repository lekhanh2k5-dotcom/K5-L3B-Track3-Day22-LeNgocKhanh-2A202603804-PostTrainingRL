"""S4 · Ví dụ tính tay cho Dr. GRPO, đặt cạnh GRPO và DAPO của CP2.

Chạy: python -m pytest submission/stretch -q

Ví dụ 1 (gộp loss). Hai completion, toàn mask 1, max_len = 4:
    per_token = [[-1], [1, 1, 1]]
  GRPO  : mean([-1]) = -1, mean([1,1,1]) = 1  ->  (-1 + 1) / 2        = 0.0
  DAPO  : tổng token / số token = (-1 + 3) / 4                         = 0.5
  Dr.GRPO: tổng token / (2 completion × 4)    = 2 / 8                  = 0.25
  GRPO cho token của completion ngắn trọng số 1/1, của completion dài 1/3;
  Dr.GRPO cho mọi token cùng trọng số 1/8, và mẫu số không phụ thuộc độ dài.

Ví dụ 2 (advantage). Nhóm reward [1, 0, 0, 1], G = 4:
  mean = 0.5  ->  Dr.GRPO: [0.5, -0.5, -0.5, 0.5]
  GRPO chia thêm cho std mẫu 0.57735 + 1e-4 -> ±0.865875...; nhóm có
  std nhỏ (gần toàn đúng/toàn sai) bị khuếch đại, Dr.GRPO thì không.
"""

import pytest

from dr_grpo import aggregate_dr_grpo, dr_grpo_advantages
from rlvr.objectives import aggregate_loss, group_advantages

PER_TOKEN = [[-1.0], [1.0, 1.0, 1.0]]
MASK = [[1], [1, 1, 1]]


def test_hand_example_aggregation():
    assert aggregate_loss(PER_TOKEN, MASK, "grpo") == 0.0
    assert aggregate_loss(PER_TOKEN, MASK, "dapo") == 0.5
    assert aggregate_dr_grpo(PER_TOKEN, MASK, 4) == 0.25


def test_mask_and_padding():
    # Token có mask 0 không tính vào tổng; mẫu số vẫn là 2 × 4.
    assert aggregate_dr_grpo([[-1.0, 9.0], [1.0, 1.0, 1.0]], [[1, 0], [1, 1, 1]], 4) == 0.25
    assert aggregate_dr_grpo([], [], 4) == 0.0


def test_length_independent_normaliser():
    # Cùng tổng loss, completion dài hay ngắn cho cùng giá trị (GRPO thì khác).
    short = aggregate_dr_grpo([[2.0]], [[1]], 4)
    long = aggregate_dr_grpo([[0.5, 0.5, 0.5, 0.5]], [[1, 1, 1, 1]], 4)
    assert short == long == 0.5
    assert aggregate_loss([[2.0]], [[1]], "grpo") != aggregate_loss([[0.5] * 4], [[1] * 4], "grpo")


def test_hand_example_advantages():
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.8658754297607016)


def test_small_std_not_amplified():
    # Nhóm 7 đúng 1 sai: GRPO đẩy advantage của mẫu sai lên ~ -2.47, Dr.GRPO giữ -0.875.
    rewards = [1, 1, 1, 1, 1, 1, 1, 0]
    assert dr_grpo_advantages(rewards, 8)[-1] == pytest.approx(-0.875)
    assert group_advantages(rewards, 8)[0][-1] == pytest.approx(-2.4743, abs=1e-3)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        aggregate_dr_grpo(PER_TOKEN, MASK, 0)
    with pytest.raises(ValueError):
        aggregate_dr_grpo([[1.0] * 5], [[1] * 5], 4)
    with pytest.raises(ValueError):
        aggregate_dr_grpo(PER_TOKEN, [[1], [1, 2, 1]], 4)
