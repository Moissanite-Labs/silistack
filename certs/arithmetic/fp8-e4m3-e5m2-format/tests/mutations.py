"""Require the intended verifier to reject each isolated fault on a clean copy."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = [sys.executable, "-I", "-B"]
if sys.flags.optimize:
    PYTHON.append("-O")
if "error" in sys.warnoptions:
    PYTHON.extend(["-W", "error"])


def check(script, argument, rejection=None):
    result = subprocess.run([*PYTHON, str(ROOT / script), str(argument)],
                            capture_output=True, text=True, check=False)
    if rejection is None:
        ok = result.returncode == 0 and not result.stderr
    else:
        expected = ["FAIL", *rejection.split()]
        ok = result.returncode == 1 and result.stderr.split()[:len(expected)] == expected
    if not ok:
        raise SystemExit(f"FAIL mutation {script} expected {rejection or 'clean baseline'}, "
                         f"exit {result.returncode}, {result.stderr.strip()}")


# Each index is zero-based. Duplicate keys deliberately hold identical values.
TABLES = (
    ("e4m3fn", 0, {"m": False}),
    ("e4m3fn", 0, "duplicate"),
    ("e4m3fn", 1, {"e": -8}),
    ("e4m3fn", 7, {"kind": "normal"}),
    ("e4m3fn", 126, {"value": "480"}),
    ("e4m3fn", 127, {"kind": "+inf"}),
    ("e4m3fn", 128, {"kind": "+0"}),
    ("e5m2", 1, {"cast_sat": 1}),
    ("e5m2", 124, {"cast_nonsat": 126}),
    ("e5m2", 129, {"m": 1}),
    ("e5m2", 255, "truncate"),
    ("midpoints", 0, {"sat": [0, 1, 1]}),
    ("midpoints", 7, {"mid": "1/64"}),
    ("midpoints", 126, {"nonsat": [126, 127, 127]}),
    ("midpoints", 128, {"sat": [2, 2, 2]}),
    ("midpoints", 250, {"nonsat": [123, 123, 124]}),
)
ALGEBRA = (
    ("products", 0, {"shift": 1}),
    ("products", 0, {"finite_dot": "0"}),
    ("products", 0, {"products_sha256": "0" * 64}),
    ("products", 1, {"nan": 0}),
    ("products", 1, {"cast_sat": [127, 124]}),
    ("scaling", 1, {"scale": "1/128"}),
    ("scaling", 2, {"codes": [0] * 4}),
    ("scaling", 4, {"scale": "2"}),
    ("scaling", 5, {"restored": ["1/3", "-1/7"]}),
)


def test_data(directory, verifier, cases):
    check(verifier, directory)
    unit = "line" if verifier == "verify_tables.py" else "row"
    for name, index, change in cases:
        path = directory / (name + ".jsonl")
        original = path.read_text(encoding="ascii")
        lines = original.splitlines(keepends=True)
        if change == "duplicate":
            lines[index] = '{"code":0,' + lines[index][1:]
        elif change == "truncate":
            del lines[index:]
        else:
            row = json.loads(lines[index])
            row.update(change)
            lines[index] = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        mutated = "".join(lines)
        if mutated == original:
            raise SystemExit(f"FAIL unchanged mutation {name} row {index}")
        path.write_text(mutated, encoding="ascii")
        check(verifier, directory, f"{path.name} {unit} {index + 1}")
        path.write_text(original, encoding="ascii")


SOURCE = (
    ("round", "if x.value == 0:\n                return sign",
              "if x.value == 0:\n                return 0"),
    ("tie", "dl == dr and hi & 1", "dl == dr and hi > 1 and hi & 1"),
    ("overflow", "q > self.boundary", "q >= self.boundary"),
    ("dot", "total += self.coefficient", "total -= self.coefficient"),
    ("scale", "scale *= 2", "scale *= 1"),
)


def test_source(path):
    original = path.read_text(encoding="utf-8")
    check("tests/api.py", path)
    for label, before, after in SOURCE:
        if original.count(before) != 1:
            raise SystemExit(f"FAIL missing or ambiguous {label} mutation")
        path.write_text(original.replace(before, after), encoding="utf-8")
        check("tests/api.py", path, label)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        data = shutil.copytree(ROOT / "data", Path(tmp) / "data")
        test_data(data, "verify_tables.py", TABLES)
        test_data(data, "verify_algebra.py", ALGEBRA)
        test_source(shutil.copyfile(ROOT / "fp8.py", Path(tmp) / "fp8.py"))
    print(f"mutations PASS data={len(TABLES) + len(ALGEBRA)} source={len(SOURCE)}")


if __name__ == "__main__":
    main()
