"""Run all exact certificates and negative tests. No third-party dependencies."""

from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from certs import geometry, training
from certs.training import CertificateError, require

TABLES = (training.binades, training.reductions, training.sgd, training.windows)


def canonical(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()


def check_row(raw, expected, label):
    require(raw is not None and expected is not None and raw == canonical(expected), label)


def verify_manifest(blobs, manifest):
    lines = [f"{sha256(blob).hexdigest()}  data/{name}\n" for name, blob in sorted(blobs.items())]
    require("".join(lines).encode("ascii") == manifest, "invalid SHA256SUMS")


def reject(fn, *args):
    try:
        fn(*args)
    except CertificateError:
        return 1
    raise CertificateError(f"undetected fault in {fn.__name__}")


def datasets():
    paths = {path.name: path for path in (ROOT / "data").iterdir()}
    require(set(paths) == {f"{fn.__name__}.jsonl" for fn in TABLES}, "unexpected data inventory")
    blobs = {name: path.read_bytes() for name, path in paths.items()}
    manifest = (ROOT / "SHA256SUMS").read_bytes()
    verify_manifest(blobs, manifest)
    faults = reject(verify_manifest, blobs, manifest[:-1])
    counts = {}
    for fn in TABLES:
        name = f"{fn.__name__}.jsonl"
        raw = blobs[name]
        faults += reject(verify_manifest, {**blobs, name: raw[:-1]}, manifest)
        rows = raw.splitlines(keepends=True)
        counts[name] = len(rows)
        for number, (line, expected) in enumerate(zip_longest(rows, fn()), 1):
            label = f"{name} line {number}"
            check_row(line, expected, label)
            # Bypass the checksum layer and corrupt every field in turn.
            for key in expected:
                corrupt = canonical({**expected, key: None})
                faults += reject(check_row, corrupt, expected, label)
        faults += reject(check_row, None, expected, label)
        faults += reject(check_row, rows[-1], None, label)
    return counts, faults


def training_mutations():
    q = training.Q
    killed = 0
    for weights in [(q(1), q(0)), (q(1, 3), q(2, 3)), (q(1), q(1)), (-1, 2)]:
        killed += reject(training.moments, 0, 1, q(1, 3), weights)
    killed += reject(training._check_state, 1, {1024: 4})
    killed += reject(training._check_state, 1, {1024: 3})
    killed += reject(training._check_state, 1, {1016: -1, 1020: 3, 1024: 2})
    killed += reject(training._polynomial_cell, q(1), q(1))
    # Substitute flawed arithmetic while keeping the same theorem checks.
    with patch.object(training, "_transition", lambda i: ((i, 4),)):
        killed += reject(list, training.sgd())
    with patch.object(training, "window", lambda a, b, f: (1, 65504)):
        killed += reject(training.scaling)
    original = training.reduce_terms
    with patch.object(training, "reduce_terms",
                      lambda fmt, terms, **kw: original(fmt, terms, compensate=False)):
        killed += reject(list, training.reductions())
    return killed


def main():
    counts, corruptions = datasets()
    print("fixtures", json.dumps(counts, sort_keys=True))
    print("geometry", json.dumps(geometry.verify(), sort_keys=True))
    print("SR cells", training.all_cells(), "mean residual=0 variance violations=0")
    print("SGD steps=1024 RTNE=1 SR_mean=0 FP32=0 states=1025")
    print("exact FP16 scale round trips", training.scaling())
    faults = geometry.mutations() + training_mutations()
    print(f"mutations rejected arithmetic={faults} data={corruptions}")
    print("Python PASS")


if __name__ == "__main__":
    main()
