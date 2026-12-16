"""Deterministic certificate producer. Run as a script to write JSON Lines."""

from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixed
import rope

DIMS = (64, 70, 96, 128, 134)
PAIRS = ((0, 0), (1, 2), (-3, 7), (127, 511), (1023, 4095),
         (8189, 8191), (16383, 16379), (32766, 32767), (65535, 65534),
         (17, 65536))


def vector(label, size, bound):
    """Reproducible synthetic inputs. No fitted parameters or random state."""
    raw = hashlib.shake_256(label.encode("ascii")).digest(2 * size)
    return tuple(int.from_bytes(raw[i:i + 2], "big") % (2 * bound + 1) - bound
                 for i in range(0, 2 * size, 2))


def exact_case(i):
    bands = (F(2, 3), F(1, 2), F(1, 3 + i % 4))
    m, n, shift = i - 13, 9 - 2 * i, (i % 7 - 3) * 5
    d = 4 * len(bands)
    h = tuple(F(a, 5) for a in vector(f"h{i}", 3, 9))
    codes = tuple(vector(f"projection{i}.{j}", 3, 15) for j in range(d))
    scales = tuple(F(1 + (i + j) % 3, 8) for j in range(d))
    w = rope.fold(codes, scales)
    bias = tuple(F(a, 7) for a in vector(f"bias{i}", d, 8))
    q = tuple(F(a, 3) for a in vector(f"query{i}", d, 12))
    k = rope.project(w, h, bias)
    joint, split = rope.affine(w, h, bias, bands, n)
    rq = rope.rotate(q, bands, m)
    shifted = rope.dot(rope.rotate(q, bands, m + shift), rope.rotate(k, bands, n + shift))
    return dict(kind="exact", bands=bands, m=m, n=n, shift=shift, h=h,
                codes=codes, scales=scales, b=bias, q=q, k=k,
                blocks=tuple(rope.power(t, m) for t in bands),
                rq=rq, joint=joint, split=split, norm_q=rope.norm2(rq),
                norm_k=rope.norm2(joint), direct=rope.dot(rq, joint),
                relative=rope.dot(q, rope.rotate(k, bands, n - m)), shifted=shifted)


def batch_case(length):
    positions = (0, 3, 11)
    bands = (F(1, 2), F(1, 3))
    shift = length - 1 - positions[-1]
    batches = []
    for batch in range(2):
        label = f"{length}.{batch}"
        q = tuple(vector(f"q{label}.{p}", 8, 7) for p in positions)
        k = tuple(vector(f"k{label}.{p}", 8, 7) for p in positions)
        base = rope.scores(q, k, bands, positions)
        translated = rope.scores(q, k, bands, positions, shift)
        batches.append(dict(q=q, k=k, base=base, translated=translated,
                            norm=rope.frobenius2(translated)))
    return dict(kind="batch", bands=bands, positions=positions, shift=shift, batches=batches)


def scale_case(i):
    bands = tuple(F(1, j) for j in range(1, 10))
    lo, hi = 2 + i % 3, 6 + i % 4
    ratio, scale = F(9 + i, 8), F(4 + i, 2)
    weights = rope.ramp(bands, lo, hi)
    return dict(kind="scaling", bands=bands, lo=lo, hi=hi, ratio=ratio,
                scale=scale, ramp=weights, ntk=rope.ntk(bands, ratio),
                yarn=rope.yarn(bands, scale, weights))


def fixed_case(d, m, n):
    label = f"{d}.{m}.{n}"
    q, k = (vector(prefix + label, d, 32767) for prefix in ("query", "key"))
    cm, cn = fixed.table(d, m), fixed.table(d, n)
    rq, rk, score = fixed.score(q, k, cm, cn)
    return dict(kind="fixed", m=m, n=n, q=q, k=k, cm=cm, cn=cn, rq=rq, rk=rk, score=score)


def records():
    for i in range(24):
        yield exact_case(i)
    for length in (8192, 16384, 32768, 65536):
        yield batch_case(length)
    for i in range(8):
        yield scale_case(i)
    for name, values in sorted(rope.witnesses().items()):
        yield dict(kind="obstruction", name=name, values=values)
    for d in DIMS:
        for m, n in PAIRS:
            yield fixed_case(d, m, n)


def encode(case):
    def as_fraction(value):
        if isinstance(value, F):
            return value.numerator if value.denominator == 1 else str(value)
        raise TypeError("unsupported record field")

    return json.dumps(case, sort_keys=True, default=as_fraction, separators=(",", ":"))


if __name__ == "__main__":
    for record in records():
        print(encode(record))
