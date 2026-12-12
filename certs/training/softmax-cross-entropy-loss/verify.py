"""Check the on-disk witnesses with exact arithmetic, independently of generation."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, product
import json
from math import factorial, lcm, prod
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
FILES = ("data/batches.jsonl", "data/rows.jsonl")
IGNORE = -100


class Rejected(ValueError):
    """A certificate invariant failed."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def check_manifest(files, manifest):
    entries = [f"{sha256(files[name]).hexdigest()}  {name}\n" for name in FILES]
    require(manifest == "".join(entries).encode("ascii"), "SHA256SUMS")


def read_data():
    paths = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "data").iterdir())
    require(tuple(paths) == FILES, "unexpected data inventory")
    files = {name: (ROOT / name).read_bytes() for name in FILES}
    check_manifest(files, (ROOT / "SHA256SUMS").read_bytes())
    records = {}
    for name, raw in files.items():
        rows = [json.loads(line) for line in raw.splitlines()]
        encoded = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                          for r in rows)
        require(rows and raw == encoded.encode("ascii"), "noncanonical JSONL")
        records[name] = rows
    return records


def rational(s):
    require(type(s) is str, "rational type")
    try:
        x = F(s)
    except (ValueError, ZeroDivisionError) as exc:
        raise Rejected("invalid rational") from exc
    require(str(x) == s, "noncanonical rational")
    return x


def vector(xs, n):
    require(type(xs) is list and len(xs) == n, "vector length")
    return [rational(x) for x in xs]


def integers(xs):
    return type(xs) is list and xs and all(type(x) is int for x in xs)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def probabilities(b, z):
    # Ratios to a fixed class avoid absolute exponentials even for large shifts.
    relative = [b ** (x - z[0]) for x in z]
    total = sum(relative)
    return [x / total for x in relative]


def check_hessian(p, h, v, claimed):
    n = len(p)
    require(all(sum(row) == 0 for row in h), "null vector")
    for i, j in product(range(n), repeat=2):
        require(h[i][j] == h[j][i], "symmetry")
        require(h[i][j] == p[i] * (int(i == j) - p[j]), "Fisher entry")
    # Eliminate the leading (n-1)-minor without using the closed-form pivots.
    a = [row[:-1] for row in h[:-1]]
    determinant = F(1)
    for k, row in enumerate(a):
        pivot = row[k]
        require(pivot > 0, "nonpositive pivot")
        determinant *= pivot
        for lower in a[k+1:]:
            factor = lower[k] / pivot
            for j in range(k + 1, n - 1):
                lower[j] -= factor * row[j]
    require(determinant == prod(p), "cofactor")
    mean = dot(p, v)
    hv = [dot(row, v) for row in h]
    centered = [x - mean for x in v]
    require(hv == [p[i] * centered[i] for i in range(n)], "Hessian action")
    second = dot(p, [x*x for x in v]) - mean**2
    variance = dot(p, [x*x for x in centered])
    require(claimed == dot(v, hv) == second == variance, "variance identity")
    require(variance >= 0 and (variance == 0) == (len(set(v)) == 1), "strict PSD")


def check_brier(p, q, gap):
    require(min(q) >= 0 and sum(q) == 1, "competitor simplex")

    def expected(score):
        # Average the actual multiclass scores over every possible outcome.
        return sum(prob * sum((value - int(i == j))**2 for j, value in enumerate(score))
                   for i, prob in enumerate(p))

    squared = sum((x - y)**2 for x, y in zip(q, p, strict=True))
    require(expected(q) - expected(p) == squared == gap, "Brier identity")
    require(gap >= 0 and (gap == 0) == (p == q), "strict propriety")


def inverse_likelihood(p, counts):
    return 1 / prod(x**k for x, k in zip(p, counts, strict=True) if k)


def check_smoothing(smooth, p, y, g, counts, loss):
    # All loss inequalities use increasing exponentiation by b^D.
    floor = inverse_likelihood(y, counts)
    require(loss >= floor and (loss == floor) == (p == y), "entropy floor")
    if smooth is None:
        return
    n = len(y)
    require(type(smooth) is list and len(smooth) == 2, "smoothing tuple")
    t, eps = smooth[0], rational(smooth[1])
    require(type(t) is int and 0 <= t < n and 0 <= eps <= 1, "smoothing domain")
    hard = [int(i == t) for i in range(n)]
    require(y == [(1 - eps)*x + eps/n for x in hard], "smoothed target")
    alpha = eps * (n - 1) / n
    require((floor > 1) == (alpha > 0), "irreducible loss")
    hard_gradient = [x - h for x, h in zip(p, hard, strict=True)]
    gap = sum(abs(u - v) for u, v in zip(g, hard_gradient, strict=True))
    require(gap == 2*alpha, "gradient displacement")
    require(sum(map(abs, g)) >= 2*abs(p[t] - y[t]), "gradient L1 bound")
    if n > 1:
        require((n-1)*dot(g, g) >= n*g[t]**2, "gradient L2 bound")
        # Best loss at this p_t shares the remaining mass equally.
        constrained = [p[t] if i == t else (1 - p[t])/(n-1) for i in range(n)]
        bound = inverse_likelihood(constrained, counts)
        require(loss >= bound >= floor, "confidence bound")
        require((loss == bound) == (not alpha or p == constrained), "bound equality")


# A block represents (maximum, partition relative to that maximum).
def merge(b, left, right):
    x, a = left
    y, c = right
    m = max(x, y)
    return m, a * b**(x-m) + c * b**(y-m)


def block(b, z, indices):
    m = max(z[i] for i in indices)
    return m, sum(b**(z[i]-m) for i in indices)


def summarize(b, z, y, chunks):
    state = None
    target = F(0)
    for indices in chunks:
        part = block(b, z, indices)
        state = part if state is None else merge(b, state, part)
        target += sum(y[i] * z[i] for i in indices)
    return state, target


def stream(b, z, y, chunks, state):
    m, total = state
    for indices in chunks:
        for i in indices:
            mass = b**(z[i]-m) / total
            yield i, mass, mass - y[i]


def trees(b, parts):
    if len(parts) == 1:
        yield parts[0]
    for i in range(1, len(parts)):
        for left in trees(b, parts[:i]):
            for right in trees(b, parts[i:]):
                yield merge(b, left, right)


def check_chunks(b, z, y, chunks, p, g, scale, loss):
    require(type(chunks) is list and all(integers(c) for c in chunks), "chunk type")
    require(sorted(i for c in chunks for i in c) == list(range(len(z))), "partition")
    state, target = summarize(b, z, y, chunks)
    m, total = state
    require(m == max(z) and total == sum(b**(x-m) for x in z), "chunk summary")
    exponent = (m - target) * scale
    require(exponent.denominator == 1 and total**scale * b**int(exponent) == loss,
            "chunked loss")
    # With at most four chunks in the corpus we can enumerate *every* merge tree.
    parts = [block(b, z, c) for c in chunks]
    tested = 0
    for order in permutations(parts):
        for result in trees(b, order):
            require(result == state, "merge order")
            tested += 1
    k = len(parts) - 1
    # (k+1)! label orders times the k-th Catalan number.
    require(tested == factorial(2*k) // factorial(k), "incomplete merge coverage")
    # All trees return exactly this state. The second pass emits one class at a time.
    emitted = stream(b, z, y, chunks, state)
    indices = (i for c in chunks for i in c)
    for expected, (i, x, d) in zip(indices, emitted, strict=True):
        require(expected == i and x == p[i] and d == g[i], "stream gradient")
    return tested


def check_row(row):
    fields = "b z shift y smooth v q chunks p g H quad brier_gap loss_power"
    require(type(row) is dict and set(row) == set(fields.split()), "row fields")
    b, z, c = rational(row["b"]), row["z"], row["shift"]
    require(b > 1 and integers(z) and type(c) is int and c != 0, "logit domain")
    n = len(z)
    y, p, g, q, v = (vector(row[key], n) for key in ("y", "p", "g", "q", "v"))
    require(min(y) >= 0 and sum(y) == 1, "target simplex")
    require(min(p) > 0 and sum(p) == 1 and p == probabilities(b, z), "softmax")
    require(g == [p[i] - y[i] for i in range(n)] and sum(g) == 0, "conservation")
    scale = lcm(*(x.denominator for x in y))
    counts = [int(x * scale) for x in y]
    loss = rational(row["loss_power"])
    require(loss == inverse_likelihood(p, counts), "powered loss")

    shifted = [b**(x+c) for x in z]
    partition = sum(shifted)
    shifted_p = [w / partition for w in shifted]
    require(shifted_p == p and [shifted_p[i]-y[i] for i in range(n)] == g, "shift")
    divisor = prod(w**k for w, k in zip(shifted, counts, strict=True))
    require(partition**scale == loss * divisor, "shifted loss")
    require(type(row["H"]) is list and len(row["H"]) == n, "matrix shape")
    h = [vector(xs, n) for xs in row["H"]]
    check_hessian(p, h, v, rational(row["quad"]))
    check_brier(p, q, rational(row["brier_gap"]))
    check_smoothing(row["smooth"], p, y, g, counts, loss)
    return check_chunks(b, z, y, row["chunks"], p, g, scale, loss)


def check_wide_stream():
    """Use a closed-form oracle for a wide row without allocating a Hessian."""
    b, pairs = F(3, 2), 32768
    z = (0, 1) * pairs + (8,)
    n = len(z)
    y = [F(0)] * n
    y[0], y[-1] = F(2, 3), F(1, 3)
    chunks = [range(i, n, 257) for i in range(257)]
    partition = pairs * (1 + b) + b**8
    expected = {x: b**x / partition for x in (0, 1, 8)}
    state, target = summarize(b, z, y, chunks)
    require(state == (8, partition / b**8) and target == F(8, 3), "wide loss")
    # The second pass can visit chunks in a different order.
    residual = F(0)
    order = (i for chunk in reversed(chunks) for i in chunk)
    emitted = stream(b, z, y, reversed(chunks), state)
    for j, (i, p, grad) in zip(order, emitted, strict=True):
        require(i == j and p == expected[z[j]] and grad == p - y[j], "wide gradient")
        residual += grad
    require(residual == 0, "wide conservation")
    return n


def flatten_mean(b, batches, width):
    """Independent full batch derivative for shared class offsets."""
    tokens = [(z, t) for batch in batches for z, t in batch if t != IGNORE]
    if not tokens:
        return None
    result = []
    for j in range(width):
        mass = sum(1 / sum(b**(x - z[j]) for x in z) for z, _ in tokens)
        hits = sum(t == j for _, t in tokens)
        result.append((mass - hits) / len(tokens))
    return result


def check_batch(row):
    fields = "b batches counts sums global_mean naive_mean bias"
    require(type(row) is dict and set(row) == set(fields.split()), "batch fields")
    b, batches, counts = rational(row["b"]), row["batches"], row["counts"]
    require(b > 1 and type(batches) is list and len(batches) >= 2, "batch domain")
    k = len(batches)
    require(integers(counts) and len(counts) == k, "count shape")
    require(type(row["sums"]) is list and len(row["sums"]) == k, "sum shape")
    n = None
    sums = []
    for j, batch in enumerate(batches):
        require(type(batch) is list and batch, "empty microbatch")
        live = 0
        for token in batch:
            require(type(token) is list and len(token) == 2, "token")
            z, t = token
            require(integers(z), "token logits")
            if n is None:
                n = len(z)
            require(len(z) == n and type(t) is int and (t == IGNORE or 0 <= t < n),
                    "token shape or class")
            if t != IGNORE:
                live += 1
        require(counts[j] == live, "live count")
        total = vector(row["sums"][j], n)
        # Subtract each token's normalized gradient from the claimed sum.
        residual = total.copy()
        for z, t in batch:
            if t == IGNORE:
                continue
            residual[t] += 1
            for i, x in enumerate(probabilities(b, z)):
                residual[i] -= x
        require(not any(residual) and sum(total) == 0, "microbatch sum")
        sums.append(total)

    def claim(key):
        return None if row[key] is None else vector(row[key], n)

    full = flatten_mean(b, batches, n)
    require(claim("global_mean") == full, "full mean")
    size = sum(counts)
    if size:
        scaled = [sum(x / size for x in col) for col in zip(*sums, strict=True)]
        require(full == scaled, "global denominator")
    if not all(counts):
        require(claim("naive_mean") is None and claim("bias") is None, "empty mean")
        return "undefined"

    naive, bias = claim("naive_mean"), claim("bias")
    require(naive is not None and bias is not None, "missing means")
    # Exact bias identity using the imbalance coefficient of each raw sum.
    weights = [F(size - k*c, k*c*size) for c in counts]
    require(bias == [dot(col, weights) for col in zip(*sums, strict=True)], "bias")
    require(naive == [full[i] + bias[i] for i in range(n)], "naive mean")
    return "biased" if any(bias) else "unbiased"


def reject(check, *args):
    try:
        check(*args)
    except Rejected:
        return 1
    raise RuntimeError(f"mutation survived {check.__name__}")


def corrupt(check, record, changes):
    killed = 0
    for path, value in changes:
        mutant = deepcopy(record)
        node = mutant
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        killed += reject(check, mutant)
    return killed


def mutations(rows, batches):
    # The hash check must fail separately from semantic checks on decoded objects.
    files = {name: (ROOT / name).read_bytes() for name in FILES}
    manifest = (ROOT / "SHA256SUMS").read_bytes()
    killed = reject(check_manifest, files, manifest[:-1])
    for name in FILES:
        killed += reject(check_manifest, {**files, name: files[name] + b" "}, manifest)

    # The second row is a nonuniform smoothing optimum. Changing the logit,
    # target or competitor can preserve normalization while breaking a witness.
    case = rows[1]
    killed += corrupt(check_row, case, [
        (["b"], "3/2"), (["b"], "1"), (["z", 0], -1), (["z", 1], True),
        (["shift"], 0), (["y", 1], "1/8"), (["y"], ["0", "1", "0"]),
        (["smooth", 1], "1/2"), (["smooth", 0], 2), (["q"], ["0", "1", "0"]),
        (["p"], ["1/4", "1/4", "1/2"]), (["g"], ["1", "0", "-1"]),
        (["H", 0, 1], "1/8"), (["H"], [["0"]*3]*3),
        (["v"], ["1"]*3), (["quad"], "-1"), (["brier_gap"], "1/3"),
        (["loss_power"], "63"), (["p", 0], "2/4"), (["chunks"], [[0, 1]]),
        (["chunks", 0], []), (["chunks", 2], [1]), (["chunks", 1], [-1]),
    ])
    killed += corrupt(check_batch, batches[0], [
        (["counts", 0], 2), (["sums", 0], ["1/2", "-1/2"]),
        (["batches", 0, 1, 1], 0), (["batches", 0, 0, 1], -1),
        (["batches", 1, 0, 0, 0], 1), (["global_mean"], ["0", "0"]),
        (["naive_mean"], ["1/4", "-1/4"]), (["bias"], ["0", "0"]),
    ])
    killed += corrupt(check_batch, batches[3], [(["naive_mean"], ["0", "0"])])
    killed += corrupt(check_batch, batches[4], [(["global_mean"], ["0", "0"])])

    # Inject faulty algorithms while keeping inputs and on-disk claims pristine.
    def unscaled(_b, a, c):
        return max(a[0], c[0]), a[1] + c[1]

    def forget_target(b, z, y, chunks, state):
        return original_stream(b, z, [F(0)] * len(y), chunks, state)

    original_stream = stream
    with patch.dict(globals(), trees=lambda b, parts: ()):
        killed += reject(check_row, case)
    with patch.dict(globals(), merge=unscaled):
        killed += reject(check_row, case)
    with patch.dict(globals(), stream=forget_target):
        killed += reject(check_row, case)
    with patch.dict(globals(), flatten_mean=lambda b, bs, n: [F(0)]*n):
        killed += reject(check_batch, batches[0])
    return killed


def main():
    data = read_data()
    rows, batches = data["data/rows.jsonl"], data["data/batches.jsonl"]
    trees_checked = sum(check_row(row) for row in rows)
    width = check_wide_stream()
    kinds = Counter(check_batch(r) for r in batches)
    require(all(kinds[key] for key in ("biased", "unbiased", "undefined")),
            "missing batch witness")
    require(any(sum(r["counts"]) == 0 for r in batches), "missing all-ignored case")
    killed = mutations(rows, batches)
    print(f"rows={len(rows)} merge_trees={trees_checked} wide_v={width} residual=0 "
          f"batches={len(batches)} biased={kinds['biased']} "
          f"unbiased={kinds['unbiased']} undefined={kinds['undefined']} "
          f"mutations_rejected={killed}")


if __name__ == "__main__":
    main()
