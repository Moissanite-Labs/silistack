"""Emit canonical JSON Lines or compare a full regeneration in memory."""

import argparse
import hashlib
import json
import runpy
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
library = runpy.run_path(str(ROOT / "fp8.py"))
FORMATS = (library["E4M3FN"], library["E5M2"])


def code_rows(source, target):
    for code in range(256):
        x = source.decode(code)
        yield dict(code=code, kind=x.kind, m=x.m, e=x.e,
                   value=None if x.value is None else str(x.value),
                   cast_sat=target.encode(x), cast_nonsat=target.encode(x, False))


def midpoint_rows():
    eps = Fraction(1, 1 << 30)
    for fmt in FORMATS:
        for i, x in enumerate(fmt.points):
            mid = fmt.boundary if i == fmt.last else (x + fmt.points[i + 1]) / 2
            probes = (mid - eps, mid, mid + eps)
            yield dict(format=fmt.name, lower=i, mid=str(mid),
                       sat=[fmt.encode(q) for q in probes],
                       nonsat=[fmt.encode(q, False) for q in probes])


def product(a, b):
    if a.value is not None and b.value is not None:
        return a.value * b.value
    if a.kind == "NaN" or b.kind == "NaN" or a.value == 0 or b.value == 0:
        return "NaN"
    return "-inf" if (a.code ^ b.code) & 128 else "+inf"


def rotations():
    """Each shift pairs a[i] with b[(i + shift) mod 256] exactly once."""
    for left in FORMATS:
        a = [left.decode(i) for i in range(256)]
        for right in FORMATS:
            b = [right.decode(i) for i in range(256)]
            for shift in range(256):
                terms = [product(x, y) for x, y in zip(a, b[shift:] + b[:shift])]
                finite = [v for v in terms if isinstance(v, Fraction)]
                total = sum(finite, Fraction(0))
                encoded = ",".join(map(str, terms)).encode("ascii")
                yield dict(left=left.name, right=right.name, shift=shift,
                           finite=len(finite), nan=terms.count("NaN"),
                           pos_inf=terms.count("+inf"), neg_inf=terms.count("-inf"),
                           products_sha256=hashlib.sha256(encoded).hexdigest(),
                           finite_dot=str(total),
                           cast_sat=[f.encode(total) for f in FORMATS],
                           cast_nonsat=[f.encode(total, False) for f in FORMATS])


def scaling():
    # Wide dynamic range, an all-zero block and a non-dyadic tail.
    inputs = [n * Fraction(2)**(-k) for k in (0, 24, 40) for n in (4, -3, 2, -1)]
    inputs.extend([Fraction(0)] * 4 + [Fraction(1, 3), Fraction(-1, 7)])
    for fmt in FORMATS:
        for size in (len(inputs), 4, 1):
            offset = 0
            for scale, codes, restored in fmt.quantize_blocks(inputs, size):
                block = inputs[offset:offset + len(codes)]
                yield dict(format=fmt.name, size=size, offset=offset,
                           values=list(map(str, block)), scale=str(scale), codes=codes,
                           restored=list(map(str, restored)))
                offset += len(block)


def datasets():
    e4, e5 = FORMATS
    yield "e4m3fn", code_rows(e4, e5)
    yield "e5m2", code_rows(e5, e4)
    yield "midpoints", midpoint_rows()
    yield "products", rotations()
    yield "scaling", scaling()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace tracked data and manifest")
    write = parser.parse_args().write

    def materialize(name, blob):
        target = ROOT / name
        if write:
            target.write_bytes(blob)
        elif target.read_bytes() != blob:
            raise SystemExit(f"regeneration mismatch in {name}")

    if write:
        (ROOT / "data").mkdir(exist_ok=True)
    manifest = {}
    for name, rows in datasets():
        key = f"data/{name}.jsonl"
        blob = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                       for row in rows).encode("ascii")
        materialize(key, blob)
        manifest[key] = hashlib.sha256(blob).hexdigest()
    if {p.name for p in (ROOT / "data").iterdir()} != {Path(k).name for k in manifest}:
        raise SystemExit("unexpected data files")
    materialize("SHA256SUMS", "".join(f"{h}  {k}\n" for k, h in manifest.items()).encode("ascii"))
    print("regeneration PASS files=5 + SHA256SUMS")


if __name__ == "__main__":
    main()
