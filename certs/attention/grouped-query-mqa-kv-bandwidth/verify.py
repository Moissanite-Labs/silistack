"""Independent exact checker. No imports from either certificate producer."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
import re
from pathlib import Path


DATA = Path(__file__).resolve().with_name("data")


class Rejected(ValueError):
    """A structural check or mathematical identity failed."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def schema(row, integers, other):
    names = integers.split()
    require(type(row) is dict and row.keys() == set(names + other.split()), "field set")
    values = [row[name] for name in names]
    require(all(type(n) is int and n > 0 for n in values), "positive integer required")
    return values


def rational(x):
    require(type(x) is str and len(x) <= 128 and
            re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", x), "expected rational string")
    try:
        value = F(x)
    except (ValueError, ZeroDivisionError) as error:
        raise Rejected("invalid fraction") from error
    require(str(value) == x, "fraction must be reduced and canonical")
    return value


def tensor(x, *shape):
    if not shape:
        return rational(x)
    require(type(x) is list and len(x) == shape[0], "tensor shape")
    return [tensor(entry, *shape[1:]) for entry in x]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm2(matrix):
    return sum(dot(row, row) for row in matrix)


def distance2(a, b):
    return sum((x - y)**2 for x, y in zip(a, b, strict=True))


def roofline(r):
    (B, S, H, G, d, b, L, peak, bw, kv, mha, mqa, work,
     weight_bytes, projection_flops) = schema(
        r, "B S H G d b L peak bandwidth kv mha mqa flops weight_bytes projection_flops",
        "ai ridge threshold time speedup prefill causal wall projection_ai")
    g, remainder = divmod(H, G)
    require(not remainder and b in (1, 2, 4), "KV layout")
    tokens = B * S
    require(kv == 2 * G * d * b * tokens, "KV reads")
    require(mha == g * kv == H * mqa, "compression")
    require(work == 4 * d * H * tokens, "two matrix products")
    ai = F(2 * g, b)
    require(rational(r["ai"]) == ai and ai * kv == work, "decode intensity")

    ridge = rational(r["ridge"])
    threshold = rational(r["threshold"])
    require(bw * ridge == peak and 2 * threshold == b * ridge, "ridge location")
    wall = "memory" if g < threshold else "compute" if g > threshold else "ridge"
    require(r["wall"] == wall, "wall classification")
    memory, compute = F(kv, bw), F(work, peak)
    require((memory > compute) == (wall == "memory") and
            (memory < compute) == (wall == "compute"), "time comparison")
    elapsed = rational(r["time"])
    require(elapsed == max(memory, compute), "latency")
    ratio = rational(r["speedup"])
    require(ratio == min(g, max(1, threshold)) and
            elapsed * ratio == max(F(mha, bw), compute), "capped speedup")

    # L queries over a fresh length-L context. Count allowed pairs directly.
    reads = 2 * B * L * G * d * b
    per_pair = 4 * B * H * d
    for label, pairs, scale in (("prefill", L * L, L),
                                ("causal", L * (L + 1) // 2, F(L + 1, 2))):
        intensity = rational(r[label])
        require(intensity == ai * scale and intensity * reads == pairs * per_pair,
                label + " intensity")
    # Separate ledger for the projection matrices when read once per batch.
    params = sum(H * d * out * d for out in (H, G, G))
    require(weight_bytes == b * params and projection_flops == 2 * params * B * L,
            "projection counts")
    require(rational(r["projection_ai"]) == F(projection_flops, weight_bytes) ==
            L * F(2 * B, b), "projection reuse")
    return H, G, b, (B, S, d, L), (peak, bw)


def softmax_identity(scores, values, grouped):
    """A coefficient at x multiplies exp(x/sqrt(d)). Compare exact sums."""
    # Grouped terms arrive as (multiplicity, sum of value vectors) per score.
    require({x: n for x, (n, _) in grouped.items()} == Counter(scores),
            "softmax denominator")
    for j, column in enumerate(zip(*values, strict=True)):
        terms = defaultdict(F)
        for x, value in zip(scores, column, strict=True):
            terms[x] += value
        require(terms == {x: v[j] for x, (_, v) in grouped.items()}, "softmax numerator")

    # Squared output norm, with the common positive denominator squared.
    # Expand every token pair on one side and only distinct scores on the other.
    flat, shared = defaultdict(F), defaultdict(F)
    for a, u in zip(scores, values):
        for b, v in zip(scores, values):
            flat[a + b] += dot(u, v)
    for a, (_, u) in grouped.items():
        for b, (_, v) in grouped.items():
            shared[a + b] += dot(u, v)
    require(flat == shared, "symbolic softmax norm")


def broadcast(r):
    H, G, S, d = schema(r, "H G S d", "q k v logits p y logits_sq p_sq y_sq")
    g, remainder = divmod(H, G)
    require(not remainder, "nonintegral group")
    queries = tensor(r["q"], H, d)
    keys, values = (tensor(r[name], G, S, d) for name in ("k", "v"))
    p = tensor(r["p"], H, S)
    scores, outputs = tensor(r["logits"], H, S), tensor(r["y"], H, d)

    # Explicit MHA layout, including separate storage for each head.
    def expand(blocks):
        return [[row.copy() for row in block] for block in blocks for _ in range(g)]

    flat_k, flat_v = expand(keys), expand(values)
    flat_scores = [[dot(q, k) for k in block] for q, block in zip(queries, flat_k)]
    flat_y = [[dot(prob, col) for col in zip(*block)] for prob, block in zip(p, flat_v)]
    require(scores == flat_scores and outputs == flat_y, "expanded MHA products")

    # Grouped order streams each KV row once for the g consumers.
    grouped_scores = [[] for _ in queries]
    grouped_y = [[F(0)] * d for _ in queries]
    symbolic = [{} for _ in queries]
    for group in range(G):
        for t in range(S):
            k, v = keys[group][t], values[group][t]
            for h in range(group * g, (group + 1) * g):
                score = sum(k[j] * queries[h][j] for j in range(d))
                grouped_scores[h].append(score)
                count, total = symbolic[h].get(score, (0, [F(0)] * d))
                symbolic[h][score] = count + 1, total
                for j in range(d):
                    total[j] += v[j]
                    grouped_y[h][j] += p[h][t] * v[j]
    require(grouped_scores == flat_scores and grouped_y == flat_y, "KV broadcast")
    uniform = all(len(set(row)) == 1 for row in scores)
    for h, prob in enumerate(p):
        require(min(prob) >= 0 and sum(prob) == 1, "probability simplex")
        if uniform:
            require(prob == [F(1, S)] * S, "constant-logit softmax")
        else:
            require(len(set(scores[h])) == len(set(prob)) == S, "varying row coverage")
    for name, matrix in (("logits", grouped_scores), ("p", p), ("y", grouped_y)):
        require(norm2(matrix) == rational(r[name + "_sq"]), name + " norm")
    for h in range(H):
        softmax_identity(flat_scores[h], flat_v[h], symbolic[h])
    return H, G, (S, d), uniform


def centroid(r):
    g, S, d = schema(r, "g S d", "heads weights mean candidate loss optimum gap")
    heads = tensor(r["heads"], g, S, d)
    weights = tensor(r["weights"], g)
    require(min(weights) >= 0 and sum(weights) == 1, "convex weights")
    vectors = [[x for row in head for x in row] for head in heads]
    mean, candidate = ([x for row in tensor(r[name], S, d) for x in row]
                       for name in ("mean", "candidate"))
    for j, column in enumerate(zip(*vectors)):
        require(sum(column) == g * mean[j], "zero-sum residual")
        require(dot(weights, column) == candidate[j], "convex combination")
    # Pairwise formula is independent of the producer's loss computation.
    pairwise = sum((distance2(x, y) for x, y in combinations(vectors, 2)), F(0))
    optimum = rational(r["optimum"])
    require(optimum * g == pairwise and
            optimum == sum(distance2(x, mean) for x in vectors), "centroid loss")
    loss, gap = rational(r["loss"]), rational(r["gap"])
    require(loss == sum(distance2(x, candidate) for x in vectors), "candidate loss")
    require(loss - optimum == gap == g * distance2(mean, candidate), "projection gap")
    require((gap > 0) == (candidate != mean), "uniqueness")
    distinct = len({tuple(x) for x in vectors})
    if distinct == 1:
        case = "constant"
    else:
        require(distinct == g, "distinct head coverage")
        if len(set(weights)) == 1:
            case = "uniform"
        else:
            case = "select" if max(weights) == 1 else "mix"
            case += "-tie" if gap == 0 else "-strict"
    return g, (S, d), case


def rank(matrix):
    """Exact elimination on the head-by-flattened-output matrix."""
    a = [row[:] for row in matrix]
    pivots = 0
    for j in range(len(a[0])):
        pivot = next((i for i in range(pivots, len(a)) if a[i][j]), None)
        if pivot is None:
            continue
        a[pivots], a[pivot] = a[pivot], a[pivots]
        basis = a[pivots]
        for i in range(pivots + 1, len(a)):
            c = a[i][j] / basis[j]
            a[i] = [x - c * y for x, y in zip(a[i], basis)]
        pivots += 1
    return pivots


def obstruction(r):
    g, d, S, T, claimed = schema(
        r, "g d S T rank", "kind q k v y shared_v shared_y optimum")
    prefix = r["kind"] == "prefix"
    require(g > 1 and (S, T, d) == ((g, g, 1) if prefix else (1, 1, g)), "layout")
    q, v, y = (tensor(r[name], g, g) for name in ("q", "v", "y"))
    k, shared_v, z = (tensor(r[name], g) for name in ("k", "shared_v", "shared_y"))
    require(not any(k), "zero logits required")
    require(all(dot(a, b) == (i == j) for i, a in enumerate(v)
                for j, b in enumerate(v)), "value orthogonality")
    require(v == [[int(i == j) for j in range(g)] for i in range(g)], "value basis")
    if prefix:
        # Identical queries, identical mask. Every shared output is head-constant.
        require(all(x == 1 for row in q for x in row), "identical queries")
        require(all(t * row[t - 1] == sum(head[:t])
                    for row, head in zip(y + [z], v + [shared_v])
                    for t in range(1, T + 1)), "causal average")
        bound = sum(F(1, t) for t in range(2, g + 1))
    else:
        # Orthogonal queries cannot affect a softmax over a singleton.
        require(q == v and y == v and z == shared_v, "one-token output")
        bound = F(g - 1)
    require(rank(y) == claimed == g and rank([z] * g) == 1, "head rank")
    # The residual has zero inner product with EVERY head-constant matrix.
    # Thus any common row w has loss bound + g * ||w - z||^2.
    require(all(sum(col) == g * value for col, value in zip(zip(*y), z)), "center")
    require(sum(distance2(row, z) for row in y) == rational(r["optimum"]) == bound > 0,
            "sharp reconstruction error")
    return r["kind"], g


def antipodal(r):
    g, d, S, T = schema(r, "g d S T",
                        "kind q k signs mean aligned logits key_sq logit_sq")
    require((g, S, T) == (2, 3, 2), "antipodal dimensions")
    q, keys = tensor(r["q"], T, d), tensor(r["k"], g, S, d)
    signs = tensor(r["signs"], g)
    mean, aligned = (tensor(r[name], S, d) for name in ("mean", "aligned"))
    logits = tensor(r["logits"], g, T, S)
    require(signs == [1, -1], "signs")
    for a, b, m, u in zip(*keys, mean, aligned):
        for pair, x, y in zip(zip(a, b), m, u):
            require(2 * x == sum(pair) == 0 and 2 * y == dot(signs, pair), "pooling")

    def score(k):
        return [[dot(query, token) for token in k] for query in q]

    require(logits == list(map(score, keys)), "antipodal logits")
    require(all(sum(row) == 0 and any(row) for head in logits for row in head),
            "nonconstant centered logits")
    for label, matrices in (("key_sq", [keys[0], mean, aligned]),
                            ("logit_sq", [logits[0], score(mean), score(aligned)])):
        energy = norm2(matrices[0])
        require(energy > 0 and list(map(norm2, matrices)) ==
                tensor(r[label], 3) == [energy, 0, energy], "retained energy")
    return "antipodal", d


def round32(n):
    """Round an integer to the nearest binary32 number, ties to even."""
    spacing = 1 << max(0, abs(n).bit_length() - 24)
    return spacing * round(F(n, spacing))


def bits32(n):
    if not n:
        return "00000000"
    exponent = abs(n).bit_length() - 1
    require(exponent < 128 and round32(n) == n, "not representable")
    significand = (abs(n) << 23) >> exponent
    return f"{((n < 0) << 31) | ((127 + exponent) << 23) | (significand - (1 << 23)):08x}"


def left_fold(terms):
    total = 0
    for term in terms:
        total = round32(total + term)
    return total


def drift(r):
    g, d, lanes = schema(r, "g d lanes", "kind q k exact scalar tiled")
    require(g == 3 and (d, lanes) in ((4, 2), (8, 2), (12, 4), (16, 4)), "tile")
    q, k = tensor(r["q"], g, d), tensor(r["k"], d)
    exact = tensor(r["exact"], g)
    require(all(x.denominator == 1 and abs(x) < 2**14 for row in q + [k] for x in row),
            "small integer input")
    scalar, tiled = [], []
    for h, row in enumerate(q):
        products = [int(x * y) for x, y in zip(row, k)]
        stripes = [products[i::lanes] for i in range(lanes)]
        require(exact[h] == dot(row, k) == sum(map(sum, stripes)), "exact dot")
        s = left_fold(map(round32, products))
        t = left_fold(left_fold(map(round32, stripe)) for stripe in stripes)
        require(s != t, "no drift")
        scalar.append(bits32(s))
        tiled.append(bits32(t))
    require(r["scalar"] == scalar and r["tiled"] == tiled, "binary32 bits")
    return "drift", d


def witness(r):
    checkers = {"prefix": obstruction, "orthogonal": obstruction,
                "antipodal": antipodal, "drift": drift}
    require(type(r) is dict and type(r.get("kind")) is str and
            r["kind"] in checkers, "unknown witness")
    return checkers[r["kind"]](r)


CHECKS = {"broadcast": broadcast, "centroid": centroid, "roofline": roofline,
          "witnesses": witness}


def grids():
    """Independent coverage contract. Neither omissions nor duplicates are allowed."""
    layouts = [(h, g) for h in (1, 6, 8, 12, 32, 64)
               for g in range(1, h + 1) if not h % g]
    shapes = [(1, 1, 1, 1), (7, 1, 1, 1), (1, 257, 1, 1),
              (1, 1, 80, 1), (1, 1, 1, 4096), (32, 131072, 128, 8192)]
    machines = [(1, 4), (1, 1), (8, 1), (17, 3), (3 * 10**14, 10**12)]
    roof = {layout + params for layout in layouts
            for params in product((1, 2, 4), shapes, machines)}
    heads = {layout + (shape, same) for layout in layouts if layout[0] <= 12
             for shape in ((1, 1), (3, 2), (5, 3), (7, 5))
             for same in (True, False) if same or shape[0] > 1}
    centroids = set()
    for g in (1, 2, 3, 4, 8):
        cases = ["constant"]
        if g > 1:
            cases.extend(["uniform", "select-strict", "mix-strict"])
        if g == 3:
            cases.extend(["select-tie", "mix-tie"])
        centroids.update(product([g], [(1, 1), (2, 3), (5, 4)], cases))
    examples = set(product(("prefix", "orthogonal"), (2, 3, 4, 8)))
    examples.update(product(["antipodal"], range(1, 5)))
    examples.update(product(["drift"], (4, 8, 12, 16)))
    return dict(roofline=roof, broadcast=heads, centroid=centroids, witnesses=examples)


def verify(directory):
    names = sorted(name + ".jsonl" for name in CHECKS)
    require(directory.is_dir() and not directory.is_symlink(), "data directory")
    entries = list(directory.iterdir())
    require({p.name for p in entries} == set(names + ["SHA256SUMS"]) and
            all(p.is_file() and not p.is_symlink() for p in entries), "file set")
    require(all(p.stat().st_size <= 2**20 for p in entries), "oversized fixture")
    manifest = "".join(f"{sha256((directory / name).read_bytes()).hexdigest()}  {name}\n"
                       for name in names)
    require((directory / "SHA256SUMS").read_bytes() == manifest.encode(), "SHA256SUMS")
    expected = grids()
    counts = Counter()
    for name, check in CHECKS.items():
        missing = expected[name]
        with (directory / (name + ".jsonl")).open("rb") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
                    require(line == (canonical + "\n").encode(), "noncanonical JSON")
                    key = check(row)
                    require(key in missing, "unexpected or duplicate case")
                    missing.remove(key)
                    counts[name] += 1
                except (ValueError, RecursionError) as error:
                    raise Rejected(f"{name}.jsonl line {line_no}: {error}") from error
        require(not missing, f"{name} missing {len(missing)} cases")
    return counts


if __name__ == "__main__":
    try:
        totals = verify(DATA)
    except (Rejected, OSError) as problem:
        raise SystemExit(str(problem)) from None
    print("Exact verification passed", " ".join(f"{k}={v}" for k, v in totals.items()),
          f"total={sum(totals.values())}")
