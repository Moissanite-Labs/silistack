"""Compile one fault at a time. Only a failure at the intended check counts."""

from pathlib import Path
import subprocess
import sys
import tempfile


NATIVE = Path(__file__).resolve().parent / "native"
# source, original expression, replacement, diagnostic fragment
MUTANTS = (
    ("kernels.c", "i - i % p.block", "i + i % p.block", "memcmp(result, reference"),
    ("batch.inc", "h + h + i", "h + h - i", "invariant(&left, &ref"),
    ("batch.inc", "sum += v", "sum -= v", "invariant(&left, &ref"),
    ("batch.inc", "active & ~miss", "active & miss", "memcmp(&result, &reference"),
    ("batch.inc", "r * LENGTH + i + 1", "(REQUESTS - r) * LENGTH - i", "memcmp(&result, &reference"),
)


def test(compiler):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        binary = root / "test"
        sources = sorted(p.name for p in NATIVE.glob("*.c"))
        for path in NATIVE.iterdir():
            if path.suffix in (".c", ".inc", ".h"):
                (root / path.name).write_bytes(path.read_bytes())

        def run():
            subprocess.run([*compiler, "-O1", *sources, "-o", binary], cwd=root, check=True)
            return subprocess.run([binary], text=True, capture_output=True, timeout=30)

        run().check_returncode()
        for name, original, fault, check in MUTANTS:
            path = root / name
            before = path.read_text(encoding="ascii")
            if before.count(original) != 1:
                raise RuntimeError(f"mutation site changed in {name} for {original!r}")
            path.write_text(before.replace(original, fault), encoding="ascii")
            result = run()
            if result.returncode != 1 or " failed " not in result.stderr or check not in result.stderr:
                raise RuntimeError(f"undetected or misdiagnosed mutation {fault!r} {result.stderr}")
            path.write_text(before, encoding="ascii")
    print(f"PASS compiled mutants={len(MUTANTS)} survivors=0")


if __name__ == "__main__":
    test(sys.argv[1:] or ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpedantic"])
