"""Negative controls against the semantic verifiers, independent of hashes."""

import json
import runpy
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
V = runpy.run_path(str(ROOT / "verify.py"))


def reject(test, *args):
    try:
        test(*args)
    except ValueError:
        return 1
    raise RuntimeError(f"undetected mutation in {test.__name__}")


def change(value):
    if type(value) is int:
        return value - 1 if value == 5 else value + 1
    if value is None:
        return "0"
    try:
        return str(Fraction(value) + 1)
    except ValueError:
        return value + "!"


def perturb(obj, check, *args):
    """Change each leaf separately and restore it even on failure."""
    count = 0
    for key in obj if isinstance(obj, dict) else range(len(obj)):
        old = obj[key]
        if isinstance(old, (list, dict)):
            count += perturb(old, check, *args)
        else:
            try:
                obj[key] = change(old)
                count += reject(check, *args)
            finally:
                obj[key] = old
    return count


def matrices(rows):
    case = V["MATRIX"]["check_case"]
    count = 0
    for i, row in enumerate(rows):
        if i in (0, 11, 35):
            count += perturb(row, case, row, i)
        else:
            for desc in row["maps"]:
                count += reject(case, dict(row, maps=[dict(d, leakage="1") if d is desc
                                                     else d for d in row["maps"]]), i)
        count += reject(case, dict(row, extra=0), i)
    return count


def boundaries(data):
    count = 0
    for key, check in (("matrices", V["MATRIX"]["check"]),
                       ("dynamics", V["DYNAMICS"]["check"]),
                       ("precision", V["PRECISION"]["check"]),
                       ("native", V["native"])):
        rows = data[key]
        count += reject(check, rows[1:])
        count += reject(check, rows + rows[:1])
    for raw in (b'{"x":0,"x":1}\n', b"[1]", b"[ 1]\n", b"[NaN]\n", b"[0]\r\n"):
        count += reject(V["decode"], raw)

    # Explicit regression for the wrong plus sign in the cubic identity.
    rows = data["dynamics"]
    plus = dict(rows[0], factor=["1", "1/4"])
    count += reject(V["DYNAMICS"]["check"], [plus, *rows[1:]])
    return count


def file_faults(executable):
    """Corrupt the actual native file and exercise the C reader end to end."""
    raw = (ROOT / "data" / "native.jsonl").read_bytes()
    first, rest = raw.split(b"\n", 1)
    count = 0
    with TemporaryDirectory() as temp:
        target = Path(temp) / "bad.jsonl"

        def run(blob):
            target.write_bytes(blob)
            result = subprocess.run([executable, target], capture_output=True, check=False)
            if result.returncode != 1 or not result.stderr:
                raise RuntimeError("native reader accepted corruption or crashed")

        for i in range(37):
            row = json.loads(first)
            row[i] = change(row[i])
            run(json.dumps(row, separators=(",", ":")).encode("ascii") + b"\n" + rest)
            count += 1
        for damaged in (rest, raw + b"\n", raw[:-1], b"\0" + raw, b"[" + b"9"*32 + raw[2:]):
            run(damaged)
            count += 1
    return count


def substitute(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"ambiguous mutation site {old}")
    return source.replace(old, new)


def source_faults(data, compiler):
    """Inject real arithmetic faults in temporary copies. Crashes do not count."""
    python_edits = [
        ("matrix_check.py", "matrices", "1 - t/4", "1 + t/4"),
        ("matrix_check.py", "matrices", "s*s / f2", "s*s * f2"),
        ("dynamics_check.py", "dynamics", "F(6889, 2000)", "F(6888, 2000)"),
        ("precision_check.py", "precision", "m += 1", "m += 0"),
    ]
    c_edits = [
        ("SUB(MUL(K(3 * 25), lin), cub)", "ADD(MUL(K(3 * 25), lin), cub)"),
        ("K(20315)", "K(20314)"),
        ("ADD(cross, cross)", "cross"),
    ]
    with TemporaryDirectory(dir=ROOT / "build") as folder:
        path = Path(folder)
        for name, key, old, new in python_edits:
            source = (ROOT / name).read_text(encoding="utf-8")
            (path / name).write_text(substitute(source, old, new), encoding="utf-8")
            reject(runpy.run_path(str(path / name))["check"], data[key])
        (path / "verify.c").write_bytes((ROOT / "native/verify.c").read_bytes())
        original = (ROOT / "native/kernel.inc").read_text(encoding="utf-8")
        for old, new in c_edits:
            (path / "kernel.inc").write_text(substitute(original, old, new), encoding="utf-8")
            subprocess.run([*compiler, "-O1", "verify.c", "-o", "fault"], cwd=path, check=True)
            result = subprocess.run([path / "fault", ROOT / "data/native.jsonl"],
                                    capture_output=True, check=False)
            if result.returncode != 1 or b"batch result differs" not in result.stderr:
                raise RuntimeError(f"C mutant survived or failed unexpectedly: {old}")
    print(f"PASS source mutations Python={len(python_edits)} C={len(c_edits)}")


def main():
    data = V["load"]()
    V["verify"](data)
    counts = {
        "matrix": matrices(data["matrices"]),
        "precision": perturb(data["precision"], V["PRECISION"]["check"], data["precision"]),
        "dynamics": perturb(data["dynamics"], V["DYNAMICS"]["check"], data["dynamics"]),
        "native": sum(perturb(row, V["native_case"], row, i)
                      for i, row in enumerate(data["native"])),
        "structural": boundaries(data),
    }
    V["verify"](data)
    print(f"PASS Python mutations={sum(counts.values())}", *(f"{k}={v}" for k, v in counts.items()))
    print(f"PASS C reader mutations={file_faults(sys.argv[1])}")
    source_faults(data, sys.argv[2:])


if __name__ == "__main__":
    main()
