"""Run faulty producers in isolation and require semantic rejection without hashes."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PYTHON = [sys.executable, "-I", "-B", "-W", "error"]

# Each edit must yield valid JSON lines and trigger its intended diagnostic.
FAULTS = [
    ("core", "ema([c]*n, b1, 1)", "ema([c]*(n+1), b1, 1)", "certificate mismatch"),
    ("core", "w/2 if name == \"adamw\"", "w/3 if name == \"adamw\"", "certificate mismatch"),
    ("core", "for x in reg]", "for x in g]", "certificate mismatch"),
    ("core", "lam*w if rule == \"adamw\"", "lam*w/s if rule == \"adamw\"", "certificate mismatch"),
    ("core", "y = -b/(a+lam)", "y = -b/lam", "certificate mismatch"),
    ("core", "decay = prod(1-lam*t for t in curve)", "decay = 1-lam*sum(curve)", "certificate mismatch"),
    ("core", "num = [tau*x for x in g]", "num = [tau*abs(x) for x in g]", "certificate mismatch"),
    ("period", "peak = max(raw, peak)", "peak = raw", "incorrect lower bound"),
    ("period", "numerator *= 1 - beta**t", "numerator *= 1", "incorrect lower bound"),
    ("precision", "and q & 1", "and not q & 1", "precision certificate mismatch"),
    ("precision", "MASTER.encode(MASTER.decode(master) - delta)",
     "MASTER.encode(MASTER.decode(master))", "precision certificate mismatch"),
    ("native", "max(8*h, second)", "second", "second EMA/max"),
    ("native", "norm > tau*tau", "norm >= tau*tau", "clip"),
]


def rejected(command, diagnostic):
    result = subprocess.run(command, capture_output=True, cwd=ROOT)
    if result.returncode != 1 or diagnostic.encode() not in result.stderr:
        raise RuntimeError(f"expected rejection for {diagnostic}, got {result!r}")


def exercise(folder):
    script, data = folder/"mutant.py", folder/"damaged.jsonl"
    for suite, before, after, error in FAULTS:
        source = (ROOT/f"proofs/{suite}_generate.py").read_text(encoding="utf-8")
        if source.count(before) != 1:
            raise ValueError(f"stale edit in {suite}: {before}")
        script.write_text(source.replace(before, after), encoding="utf-8")
        altered = subprocess.check_output([*PYTHON, script])
        for line in altered.splitlines():
            json.loads(line)
        data.write_bytes(altered)
        rejected([*PYTHON, f"proofs/{suite}_verify.py", data], error)
    original = (ROOT/"data/native.jsonl").read_bytes()
    lines = original.splitlines(keepends=True)
    engine = ROOT/"build/engine"
    for broken in (b"".join(lines[:-1]), original+lines[0], b"[0]\n"+original,
                   original.replace(b"1000000,", b"9223372036854775808,", 1)):
        data.write_bytes(broken)
        rejected([engine, data], "invalid native certificate")
    for field in (8, 9, 10, 11, 14, 15):
        row = json.loads(lines[0])
        row[field] ^= 1
        data.write_bytes(json.dumps(row, separators=(",", ":")).encode()+b"\n"+b"".join(lines[1:]))
        rejected([engine, data], "native fixture vs integer oracle")
    print(f"fault injection rejected Python producers={len(FAULTS)} native files=10")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        exercise(Path(tmp))
