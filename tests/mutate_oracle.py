"""Single-site source changes and independently rehashed, false certificates."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


SOURCE = [
    ("(3, 7), (2, 15)", "(3, 8), (2, 15)", "range"),
    ("fmt and code == 124", "fmt and code == 125", "NaNs"),
    ("if byte & 128", "if byte & 64", "signed zero"),
    ("left == right and lo % 2 == 1", "left == right and lo % 2 == 0", "tie parity"),
    ("value <= grid[1] / 2", "value <= grid[1]", "tie parity"),
    ("and last % 2", "and not last % 2", "tie parity"),
    ("last if sat else last + 1", "last if sat else last", "tie parity"),
    ("peak * (1 << margin)", "peak * (2 << margin)", "headroom identity"),
    ("if peak else F(1)", "if peak else F(2)", "certificate mismatch in certificates/streams.json"),
    ("ring[t % h] = amax", "ring[t % h] = seed", "ring invariant"),
    ("past[-h:])\n        factor", "past[-h-1:])\n        factor", "stale resolution"),
    ("spacing = GRID[fmt][1] / factor", "spacing = GRID[fmt][1] / fresh", "stale resolution"),
    ("factor = scale(7, fmt, m)", "factor = scale(7, fmt, 0)", "spike absorbed"),
    ("half = step / 2", "half = step", "zero tie"),
    ("local = scale(max(values), 0, 0)", "local = factor", "normal block"),
    ("(b - a) / (b + a)", "(b - a) / (2 * a)", "normal relative error"),
    ("normal32(x * inv)", "normal32(x / s)", "one binary32 ulp above tie"),
    ("round(value / unit)", "int(value / unit)", "reciprocal of seven"),
    ("0x7fffffff\n    if mag >", "0x7ffffffe\n    if mag >", "certificate mismatch in certificates/streams.json"),
]


def source_tests(directory):
    source = Path("oracle.py").read_text(encoding="utf-8")
    candidate = directory / "variant.py"
    for old, new, reason in SOURCE:
        if source.count(old) != 1 or old == new:
            raise ValueError(f"ambiguous source edit {old!r}")
        candidate.write_text(source.replace(old, new), encoding="utf-8")
        run = subprocess.run([sys.executable, "-I", "-O", "-B", "-W", "error", candidate],
                             capture_output=True, text=True, timeout=90)
        if run.returncode != 1 or not run.stderr.rstrip().endswith("ValueError: " + reason):
            raise RuntimeError(f"expected {reason!r} for {old!r}, got {run.stderr!r}")
    print(f"Python source mutations killed {len(SOURCE)}/{len(SOURCE)}")


def corruptions(valid):
    for file, key, replacement in (
        ("lattice.json", ("E4M3", "decode", 128), "0"),
        ("lattice.json", ("E4M3", "decode", 127), "Inf"),
        ("lattice.json", ("E5M2", "decode", 123), "57345"),
        ("lattice.json", ("E4M3", "transitions", 252, 5, 1), 895),
        ("lattice.json", ("E5M2", "transitions", 246, 4, 1), 123),
        ("scaling.json", ("delayed", "E4M3", "spike", 0, "scale"), "32"),
        ("scaling.json", ("delayed", "E5M2", "stale", "records", 4, 1), 1),
        ("scaling.json", ("masking", "zero_through"), "1/56"),
        ("scaling.json", ("masking", "blocks", 1, "samples", 0, 2), 0),
        ("scaling.json", ("reciprocal", "E4M3", "mul_code"), 60),
        ("streams.json", ("history.bin", "bytes"), 8),
        ("streams.json", ("history.bin", "sha256"), "0" * 64),
        ("streams.json", ("history.bin", "steps"), 0),
        ("streams.json", ("batch.bin", "rows"), 1),
        ("streams.json", ("batch.bin", "sha256"), "f" * 64),
        ("streams.json", ("batch.bin", "policies"), 3),
    ):
        file = "certificates/" + file
        data = node = json.loads(valid[file])
        for part in key[:-1]:
            node = node[part]
        node[key[-1]] = replacement
        yield file, (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("ascii")
    yield "SHA256SUMS", valid["SHA256SUMS"][::-1]


def certificate_tests(directory):
    oracle = runpy.run_path("oracle.py")
    expected = dict(oracle["certificates"]())
    compare = oracle["compare"]
    (directory / "certificates").mkdir()
    for name, data in expected.items():
        (directory / name).write_bytes(data)
    compare(str(directory), expected.items())
    count = 0
    for name, data in corruptions(expected):
        if data == expected[name]:
            raise RuntimeError(f"no change in {name}")
        (directory / name).write_bytes(data)
        if name != "SHA256SUMS":
            old = hashlib.sha256(expected[name]).hexdigest().encode()
            new = hashlib.sha256(data).hexdigest().encode()
            (directory / "SHA256SUMS").write_bytes(expected["SHA256SUMS"].replace(old, new))
        try:
            compare(str(directory), expected.items())
        except ValueError as exc:
            if str(exc) != "certificate mismatch in " + name:
                raise
        else:
            raise RuntimeError(f"accepted modified {name}")
        (directory / name).write_bytes(expected[name])
        (directory / "SHA256SUMS").write_bytes(expected["SHA256SUMS"])
        count += 1
    print(f"Certificate and manifest mutations killed {count}/{count}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        source_tests(Path(work))
        certificate_tests(Path(work))
