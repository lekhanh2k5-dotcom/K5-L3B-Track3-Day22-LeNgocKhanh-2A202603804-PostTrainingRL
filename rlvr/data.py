"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from rlvr.prompting import prompt_hash

_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_DIGITS = "0123456789"
_SPACES = " \t\n\r\f\v"


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tokenize(expr: str) -> list:
    """Tách token: ("num", int), ("op", "+-*"), ("(",), (")",)."""
    tokens, i, expect_operand = [], 0, True
    while i < len(expr):
        ch = expr[i]
        if ch in _SPACES:
            i += 1
            continue
        if ch in _DIGITS or (ch == "-" and expect_operand):
            start = i
            if ch == "-":
                i += 1
                if i >= len(expr) or expr[i] not in _DIGITS:
                    raise ValueError("Dấu âm phải đứng liền trước một số")
            while i < len(expr) and expr[i] in _DIGITS:
                i += 1
            if not expect_operand:
                raise ValueError("Thiếu toán tử giữa hai số")
            tokens.append(("num", int(expr[start:i])))
            expect_operand = False
            continue
        if ch in "+-*":
            if expect_operand:
                raise ValueError("Toán tử thiếu toán hạng")
            tokens.append(("op", ch))
            expect_operand = True
        elif ch == "(":
            if not expect_operand:
                raise ValueError("Thiếu toán tử trước ngoặc")
            tokens.append(("(",))
        elif ch == ")":
            if expect_operand:
                raise ValueError("Ngoặc đóng sai chỗ")
            tokens.append((")",))
        else:
            raise ValueError(f"Ký tự không hợp lệ: {ch!r}")
        i += 1
    if not tokens or expect_operand:
        raise ValueError("Biểu thức rỗng hoặc thiếu toán hạng")
    return tokens


def _parse_sum(tokens, pos):
    pos, node = _parse_product(tokens, pos)
    while pos < len(tokens) and tokens[pos][0] == "op" and tokens[pos][1] in "+-":
        op = tokens[pos][1]
        pos, right = _parse_product(tokens, pos + 1)
        node = (op, node, right)
    return pos, node


def _parse_product(tokens, pos):
    pos, node = _parse_atom(tokens, pos)
    while pos < len(tokens) and tokens[pos] == ("op", "*"):
        pos, right = _parse_atom(tokens, pos + 1)
        node = ("*", node, right)
    return pos, node


def _parse_atom(tokens, pos):
    if pos >= len(tokens):
        raise ValueError("Thiếu toán hạng")
    tok = tokens[pos]
    if tok[0] == "num":
        return pos + 1, tok[1]
    if tok[0] == "(":
        try:
            pos, node = _parse_sum(tokens, pos + 1)
        except RecursionError as exc:
            raise ValueError("Biểu thức quá sâu") from exc
        if pos >= len(tokens) or tokens[pos][0] != ")":
            raise ValueError("Thiếu ngoặc đóng")
        return pos + 1, node
    raise ValueError("Biểu thức sai cú pháp")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in "+*" and right < left:
        left, right = right, left
    return "(" + left + op + right + ")"


def _validate_passrates(passrates) -> dict:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách")
    rows = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family sai: {task_id}")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int từ 0 đến 8: {task_id}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {task_id}")
        if task_id in rows:
            raise ValueError(f"ID trùng: {task_id}")
        rows[task_id] = row
    return rows


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize(expr)
    pos, tree = _parse_sum(tokens, 0)
    if pos != len(tokens):
        raise ValueError("Biểu thức sai cú pháp")
    try:
        return _canonical(tree)
    except RecursionError as exc:  # cây quá sâu
        raise ValueError("Biểu thức quá sâu") from exc


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if isinstance(heldout_families, str):
        raise ValueError("heldout_families phải là tuple họ bài")
    try:
        held = set(heldout_families)
    except TypeError as exc:
        raise ValueError("heldout_families không hợp lệ") from exc
    if not all(isinstance(f, str) and f for f in held):
        raise ValueError("heldout_families không hợp lệ")
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        task_id, family, expr, prompt, split = (row.get(k) for k in ("id", "family", "expr", "prompt", "split"))
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family sai: {task_id}")
        if not isinstance(expr, str):
            raise ValueError(f"expr sai: {task_id}")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"prompt sai: {task_id}")
        if split not in _SPLITS:
            raise ValueError(f"split sai: {task_id}")
        if family in held:
            target = "heldout"
        elif split in ("train_pool", "dev"):
            target = split
        else:
            raise ValueError(f"Họ {family} không thuộc held-out nhưng split là {split}")
        try:
            fingerprint = expr_fingerprint(expr)
        except TypeError as exc:
            raise ValueError(f"expr sai: {task_id}") from exc
        canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((task_id, _SPLIT_PRIORITY[target], canonical_row, target, fingerprint, prompt_hash(prompt), row))
    prepared.sort(key=lambda item: item[:3])
    out = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    for task_id, _, _, target, fingerprint, digest, row in prepared:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_prints.add(fingerprint)
        out[target].append(copy.deepcopy(row))
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int >= 1")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    rows = _validate_passrates(passrates)
    if n == 0:
        return []
    eligible = sorted((r for r in rows.values() if lo <= r["c"] <= hi), key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}")
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    queues = {}
    for r in eligible:
        queues.setdefault(r["family"], []).append(r["id"])
    order = sorted(queues)
    picked, cursor = [], {f: 0 for f in order}
    while len(picked) < n:
        for family in order:
            if len(picked) == n:
                break
            if cursor[family] < len(queues[family]):
                picked.append(queues[family][cursor[family]])
                cursor[family] += 1
    return picked


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    rows = _validate_passrates(passrates)
    if isinstance(ids, (str, bytes)) or not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách")
    if len(set(ids)) != len(ids):
        raise ValueError("ID bị lặp")
    if not ids:
        return 0.0
    total = 0.0
    for task_id in ids:
        if task_id not in rows:
            raise ValueError(f"Thiếu ID: {task_id}")
        total += zero_std_prob(rows[task_id]["c"] / 8, G)
    return total / len(ids)
