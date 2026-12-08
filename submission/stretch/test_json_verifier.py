"""S3 · Test cho verifier JSON. Chạy: python -m pytest submission/stretch -q"""

import pytest

from json_verifier import parse_net_quantity, verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -12}\n', "-12"),
    ('{"net_quantity": 0}', "0"),
    ('{\n  "net_quantity": 7\n}', "7"),
])
def test_valid_json_scores_one(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định giữ giá trị sau cùng nên sẽ chấm đúng nhầm ca này.
    text = '{"net_quantity": 9, "net_quantity": 135}'
    assert parse_net_quantity(text) is None
    assert verify_json(text, "135") == 0.0


def test_nested_duplicate_keys_rejected():
    assert verify_json('{"net_quantity": 135, "meta": {"a": 1, "a": 2}}', "135") == 0.0


@pytest.mark.parametrize("value", ["true", "false"])
def test_bool_rejected(value):
    # True == 1 trong Python: so sánh lỏng sẽ chấm đúng nhầm khi answer là "1".
    text = '{"net_quantity": %s}' % value
    assert parse_net_quantity(text) is None
    assert verify_json(text, "1") == 0.0
    assert verify_json(text, "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 12}',            # sai giá trị
    '{"net_quantity": 135.0}',         # float, không phải số nguyên
    '{"net_quantity": "135"}',         # chuỗi
    '{"net_quantity": null}',
    '{"net_quantity": [135]}',
    '{"net_quantity": NaN}',
    '{"net_quantity": 135, "note": "ok"}',  # khóa thừa
    '{"net_qty": 135}',                # sai tên khóa
    '[{"net_quantity": 135}]',         # không phải object
    'Đáp số: 135',                     # không phải JSON
    '{"net_quantity": 135} Đáp số: 135',  # thừa chữ sau JSON
    '{"net_quantity": 135',            # JSON hỏng
])
def test_wrong_value_or_shape_rejected(text):
    assert verify_json(text, "135") == 0.0


def test_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 135}', "0135") == 0.0
    assert verify_json('{"net_quantity": 135}', "135", truncated="no") == 0.0
