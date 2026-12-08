"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_ROW_TYPES = {"checkpoint": str, "family": str, "id": str, "sample_idx": int, "greedy": bool,
              "formatted": bool, "truncated": bool, "correct": int, "length": int}


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict")
    for name, kind in _ROW_TYPES.items():
        if name not in row:
            raise ValueError(f"Thiếu trường {name}")
        value = row[name]
        if kind is str:
            ok = isinstance(value, str) and value != ""
        else:
            ok = type(value) is kind
        if not ok:
            raise ValueError(f"Trường {name} sai kiểu")
    if row["sample_idx"] < 0 or row["length"] < 0 or row["correct"] not in (0, 1):
        raise ValueError("Giá trị ngoài miền")


def _mean(values) -> float:
    return math.fsum(values) / len(values)


def _block(pairs: list, ks: list) -> dict:
    """Các chỉ số của một tập cặp (checkpoint, id)."""
    block = {}
    for k in ks:
        block[f"pass_at_{k}"] = _mean([pass_at_k(len(p["sampled"]), sum(r["correct"] for r in p["sampled"]), k)
                                       for p in pairs])
    rows = [r for p in pairs for r in p["sampled"] + p["greedy"]]
    block["greedy_accuracy"] = _mean([p["greedy"][0]["correct"] for p in pairs])
    block["format_rate"] = _mean([float(r["formatted"]) for r in rows])
    block["truncation_rate"] = _mean([float(r["truncated"]) for r in rows])
    block["mean_length"] = _mean([r["length"] for r in rows])
    return block


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for value in (n, c, k):
        if type(value) is not int:
            raise ValueError("n, c, k phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for data in (a, b, families):
        if not isinstance(data, dict):
            raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID, ít nhất một ID")
    if not all(isinstance(i, str) and i for i in ids):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_real(a[i]) and _is_real(b[i]) for i in ids):
        raise ValueError("Điểm phải là số hữu hạn")
    if not all(isinstance(families[i], str) and families[i] for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương")
    if type(seed) is not int:
        raise ValueError("seed phải là int")
    delta = {i: a[i] - b[i] for i in ids}
    groups = {}
    for i in sorted(ids):
        groups.setdefault(families[i], []).append(delta[i])
    ordered = [groups[f] for f in sorted(groups)]
    total = len(ids)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for values in ordered:
            m = len(values)
            drawn.extend(values[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    point = math.fsum(delta[i] for i in sorted(ids)) / total
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list phải là dãy int dương")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là dãy int dương") from exc
    if not ks or not all(type(k) is int and k >= 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy int dương, không trùng")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    pairs = {}
    for row in rows:
        _check_row(row)
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "sampled": [], "greedy": [], "idx": set()})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID thuộc nhiều họ: {row['id']}")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError(f"Trùng sample_idx: {row['checkpoint']} {row['id']}")
        pair["idx"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "sampled"].append(row)
    for (checkpoint, task_id), pair in pairs.items():
        if not pair["sampled"] or len(pair["greedy"]) != 1:
            raise ValueError(f"Cần ít nhất một mẫu thường và đúng một greedy: {checkpoint} {task_id}")
        if max(ks) > len(pair["sampled"]):
            raise ValueError(f"k lớn hơn số mẫu thường: {checkpoint} {task_id}")
    out = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        mine = {task_id: pair for (ck, task_id), pair in pairs.items() if ck == checkpoint}
        summary = _block(list(mine.values()), ks)
        families = sorted({pair["family"] for pair in mine.values()})
        summary["by_family"] = {f: _block([p for p in mine.values() if p["family"] == f], ks) for f in families}
        out[checkpoint] = summary
    return out
