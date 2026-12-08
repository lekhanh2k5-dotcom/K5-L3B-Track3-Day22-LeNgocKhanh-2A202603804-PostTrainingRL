"""R6.2 · Test cho cách vá exploit NBSP. Chạy: python -m pytest submission/stretch -q"""

import pytest

from patched_weak_verifier import has_unicode_space, patched_weak_verifier, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT


def test_exploit_reproduced_on_weak_verifier():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0


@pytest.mark.parametrize("space", [" ", " ", " ", "　", "​", "﻿"])
def test_patch_blocks_unicode_spaces(space):
    text = f"Đáp số:{space}135"
    assert has_unicode_space(text)
    assert patched_weak_verifier(text, "135") == 0.0


@pytest.mark.parametrize("text,answer", [
    ("Đáp số: 135", "135"),
    ("Tồn đầu 120, nhập 45, xuất 30.\n120 + 45 - 30 = 135\nĐáp số: 135\n", "135"),
    ("Đáp số: -12", "-12"),
])
def test_correct_answers_still_pass(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0
