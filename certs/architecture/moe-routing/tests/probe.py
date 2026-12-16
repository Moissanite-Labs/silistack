"""Run independent controls, prepare native tests and emit stable results."""

from fractions import Fraction as Q
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "tests"))
from moe_certs.binary32 import encode, stability
from moe_certs.witness import SCHEMA, accepts, generate, instance
import mutations


def controls(v):
    offsets = {}
    j = 0
    for name, size in SCHEMA:
        offsets[name] = j
        j += size
    yield True, v
    alt = list(v)
    alt[offsets["subset"]:offsets["degrees"]] = [1]*16
    alt[offsets["degrees"]:offsets["accepted"]] = [10, 2, 2, 2, 0, 0, 0, 0]
    yield True, alt
    for shift in (-37, 1):
        alt = list(v)
        for field, length in (("bias", 8), ("alpha", 16)):
            for i in range(length):
                alt[offsets[field]+i] += shift
        yield shift < 0, alt
    alt = list(v)
    for name in ("aux_num", "aux_den"):
        alt[offsets[name]] *= 2
    yield False, alt
    yield False, ()
    yield False, v + (0,)
    for i, value in enumerate(v):
        yield False, v[:i] + v[i+1:]
        for new in (value-1, value+1, -(1 << 63), (1 << 63)-1, -1000001, 1000001):
            yield False, v[:i] + (new,) + v[i+1:]


def words(*numbers):
    return struct.pack(f"={len(numbers)}I", *numbers)


def rounding():
    for E in (8, 16, 64, 128):
        for k in (1, 2, 4, 8):
            yield [1]*E, [Q(e % 2, 2**24) for e in range(E)], k
            yield [Q(e, 2**150) for e in range(E)], [0]*E, k
            yield [Q(e, 3) for e in range(E)], [Q(-e, 3) for e in range(E)], k
            for t in range(3):
                yield ([Q((113*e + t) % 97 - 48, 37) for e in range(E)],
                       [Q((79*e+t) % 29 - 14, 101) for e in range(E)], k)
    for row in instance()[1]:
        for b in (0, Q(-3, 200)):
            yield row, [b] + [0]*7, 1


def main(build):
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    log = io.StringIO()
    results = unittest.TextTestRunner(stream=log).run(suite)
    if not results.wasSuccessful() or results.skipped:
        raise RuntimeError(log.getvalue())
    v = generate()
    count = mutations.run(build, v)
    stream = bytearray()
    verdicts = []
    for expected, fields in controls(v):
        if accepts(fields) is not expected:
            raise RuntimeError(f"incorrect verdict at {len(verdicts)}")
        verdicts.append(int(expected))
        stream += words(len(fields))
        stream += struct.pack(f"={len(fields)}q", *fields)
    bit_cases = bytearray()
    total = protected = changed = 0
    for row, b, k in rounding():
        cert = stability(row, b, k)
        bit_cases += words(len(row), k, *map(encode, row), *map(encode, b), *cert.machine)
        total += 1
        protected += cert.protected
        changed += set(cert.machine) != set(cert.exact)
    data = words(len(verdicts)) + stream + words(total) + bit_cases
    (build / "cases.bin").write_bytes(data)
    clean = "".join(map(str, verdicts)) + "\n"
    mutated = clean[0] + "0"*count + clean[1:]
    (build / "expected").write_text(mutated)
    (build / "clean").write_text(clean)
    print(json.dumps({
        "unit_tests": results.testsRun, "valid_controls": sum(verdicts),
        "rejections": verdicts.count(0), "mutants_killed": count,
        "mutants_total": count, "verdict_sha256": hashlib.sha256(mutated.encode()).hexdigest(),
        "binary32_rows": total, "protected": protected, "set_changes": changed,
    }, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
