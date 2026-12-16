"""Verify the committed certificate bundle, without loading any generator."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = "82009430c97ef52cc84f355a00f58471f52fd9894b59550aa3bc6fb8c84514e3"
NAMES = ("dynamics", "matrices", "native", "precision")
MATRIX = runpy.run_path(str(ROOT / "matrix_check.py"))
DYNAMICS = runpy.run_path(str(ROOT / "dynamics_check.py"))
PRECISION = runpy.run_path(str(ROOT / "precision_check.py"))


def decode(line):
    record = json.loads(line)
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if canonical.encode("ascii") + b"\n" != line:
        raise ValueError("noncanonical JSON line")
    return record


def load(root=ROOT):
    data = root / "data"
    if {p.name for p in data.iterdir()} != {name + ".jsonl" for name in NAMES}:
        raise ValueError("dataset file set")
    manifest = (root / "SHA256SUMS").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("manifest digest")
    entries = {}
    for name, stamp in zip(NAMES, manifest.splitlines(), strict=True):
        path = data / (name + ".jsonl")
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if stamp != f"{digest}  data/{path.name}".encode("ascii"):
            raise ValueError(f"{name} digest")
        entries[name] = [decode(line) for line in raw.splitlines(keepends=True)]
    return entries


def native_case(row, index):
    if (type(row) is not list or len(row) != 37 or any(type(x) is not int for x in row)
            or any(abs(x) > 5 for x in row[:12])):
        raise ValueError("native input")

    # Cayley-Hamilton reduces the square of a 2x2 Gram to a linear polynomial.
    x, y, u, v = (row[i:i+3] for i in range(0, 12, 3))

    def dot(a, b):
        return sum(p*q for p, q in zip(a, b))

    a, b, d = dot(x, x), dot(x, y), dot(y, y)
    t, det = a+d, a*d-b*b
    if [a, b, b, d] != row[12:16]:
        raise ValueError("native Gram")
    for i, (left, right) in enumerate(zip(x, y)):
        for j, z, w in ((i, left, a*left+b*right), (i+3, right, b*left+d*right)):
            h = t*w-det*z
            if (row[16+j] != 75*z-w or row[22+j] != 9375*z-250*w+3*h
                    or row[28+j] != 5*(4305625*z-238750*w+4063*h)):
                raise ValueError("native polynomial")
    defect = (25-dot(u, u))**2 + (25-dot(v, v))**2 + 2*dot(u, v)**2
    tr = dot(x, u)+dot(y, v)
    if [defect, tr, t] != row[-3:]:
        raise ValueError("native scalar fields")
    if index < 256:
        # With O row-isometric, tr(G O^T) = ||G||_* iff its nonnegative
        # square equals the sum of squares plus twice the singular product.
        gap = tr*tr-25*t
        if defect or tr < 0 or gap < 0 or gap**2 != 2500*det:
            raise ValueError("native polar attainment")


def native(rows):
    if len(rows) != 4099:
        raise ValueError("native record count")
    for index, row in enumerate(rows):
        native_case(row, index)


def verify(data):
    MATRIX["check"](data["matrices"])
    DYNAMICS["check"](data["dynamics"])
    PRECISION["check"](data["precision"])
    native(data["native"])


if __name__ == "__main__":
    bundle = load()
    verify(bundle)
    counts = " ".join(f"{name}={len(rows)}" for name, rows in bundle.items())
    print(f"PASS {counts} maps=192 leakage=0 polar_pairs=256")
