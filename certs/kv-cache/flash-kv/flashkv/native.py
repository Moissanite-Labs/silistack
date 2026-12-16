"""Run the binary protocol and certify the returned binary32 values as rationals."""

from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import struct
import subprocess

from . import oracle

ATTENTION, FWHT, DOT, PACK = range(1, 5)
TOLERANCE = Q(1, 1 << 19)


def require(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


def binary(values):
    return struct.pack(f"<{len(values)}f", *values)


def decode(data):
    return [Q(x) for x in struct.unpack(f"<{len(data)//4}f", data)]


def header(op, n, d, param):
    return struct.pack("<4I", op, n, d, param)


def execute(program, mode, data):
    p = subprocess.run([program, mode], input=data, capture_output=True, timeout=20)
    if p.returncode or p.stderr:
        raise RuntimeError((program, mode, p.returncode, p.stderr[:500]))
    return p.stdout


def mixed(d, bits, n=5):
    """Off-grid values with dyadic scale, ties of both signs and zero groups."""
    limit = {2: 1, 4: 7}[bits]
    keys = []
    for g in range(n * d // 32):
        scale = Q(1 << (g % 6), 8) if g != 3 else Q(0)
        levels = [Q((37*i + 11*g + i*i) % (4*limit + 1), 2) - limit for i in range(32)]
        levels[:5] = [-limit, Q(-1, 2), Q(1, 2), 0, limit]
        keys.extend(x * scale for x in levels)
    query = [Q((i * i * 13 + i * 41 + 17) % 79 - 39, 8) for i in range(d)]
    return keys, query


def uneven(d):
    """Rising and falling block maxima with a partial final tile."""
    scores = [((j * 19) % 7) + (1, 4, 0, 2)[j // 32] for j in range(99)]
    rows = [[(i * 3 + i*i + 7*j + i*j) % 23 - 11 for j in range(d)]
            for i in range(len(scores))]
    return scores, rows


def error(value, bounds):
    return max(abs(value - end) for end in bounds)


def dispatch(program):
    mode = execute(program, "probe", b"").decode("ascii").strip()
    require(mode in ("avx512f", "scalar"), mode)
    return mode


def cpu_avx512():
    info = Path("/proc/cpuinfo")
    if not info.is_file():
        return None
    flags = [line.split() for line in info.read_text().splitlines() if line.startswith("flags")]
    return bool(flags) and all("avx512f" in row for row in flags)


def report(program):
    from . import softmax

    digest = sha256()
    requests = 0

    def run(op, n, d, param, body):
        nonlocal requests
        data = header(op, n, d, param) + body
        scalar = execute(program, "scalar", data)
        auto = execute(program, "auto", data)
        require(scalar == auto, ("binary disparity", op, n, d, param))
        digest.update(data[:16] + auto)
        requests += 1
        return auto

    def check_cache(keys, query, bits):
        d = len(query)
        n = len(keys) // d
        scales, codes, recovered = oracle.nearest(keys, bits)
        blob = run(PACK, n, d, bits, binary(keys))
        m = len(scales) * 4
        require(decode(blob[:m]) == scales and codes == blob[m:], "pack")
        dot = decode(run(DOT, n, d, bits, binary(query) + blob))
        require(dot == oracle.dots(query, recovered), "dot")
        return dot

    maxima = {}
    hd = {}
    for d in (64, 128):
        scores, rows = uneven(d)
        exact = [oracle.average(scores, col) for col in zip(*rows)]
        for tile in (32, 64):
            out = run(ATTENTION, len(scores), d, tile, binary(scores) + b"".join(map(binary, rows)))
            require(len(out) == 4*d, "attention shape")
            maxima[f"tail_{d}_{tile}"] = max(map(error, decode(out), exact))
        q = [(i * 19 + i*i) % 43 - 21 for i in range(d)]
        x = [35, 7] + [0]*30 + [35, -7] + [0]*(d-34)
        hx, hq = (decode(run(FWHT, 1, d, 0, binary(z))) for z in (x, q))
        require(hx == oracle.walsh(x) and hq == oracle.walsh(q), "Walsh transform")
        for bits in (2, 4):
            check_cache(*mixed(d, bits), bits)
            result = check_cache(hx, hq, bits)[0] / d
            hd[f"{d}_{bits}"] = str(result - oracle.dots(q, x)[0])
            require(result == oracle.dots(q, x)[0], "spread reconstruction")

    for name, (scores, values) in softmax.cases().items():
        lo, hi = oracle.average(scores, values)
        ref_lo, ref_hi = softmax.reference(scores, values)
        require(lo <= ref_lo <= ref_hi <= hi, ("cross-check", name))
        for d in (64, 128):
            gains = [Q((-1)**i, 1 << (i % 7)) for i in range(d)]
            table = {v: binary([v * a for a in gains]) for v in set(values)}
            body = binary(scores) + b"".join(table[v] for v in values)
            for tile in (32, 64):
                out = decode(run(ATTENTION, len(scores), d, tile, body))
                require(len(out) == d, "attention shape")
                maxima[f"{name}_{d}_{tile}"] = max(
                    error(y, (a * lo, a * hi)) for a, y in zip(gains, out))
    long_bound = max(v for name, v in maxima.items() if not name.startswith("tail_"))
    require(long_bound < Q(1, 1 << 23), "long-context error")
    require(max(maxima.values()) < TOLERANCE, maxima)
    return {"requests_per_path": requests, "response_sha256": digest.hexdigest(),
            "long_context_max_abs_bound": str(long_bound),
            "attention_max_abs_bound": str(max(maxima.values())),
            "attention_bounds": {k: str(v) for k, v in maxima.items()},
            "spread_dot_errors": hd}
