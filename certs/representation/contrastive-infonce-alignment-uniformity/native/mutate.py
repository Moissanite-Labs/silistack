"""Inject one arithmetic or masking error at a time and require a precise rejection."""

from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


# The named field must be the first discrepancy. A build failure, signal,
# unrelated diagnostic or status from an unavailable ISA never counts.
COMMON = [
    ("off_diagonal", "-(int64_t)k * norm", "(int64_t)k * norm"),
    ("margin", "row[i] = row[i ^ 1] = -norm;", "row[i ^ 1] = -norm;"),
]
SCALAR = [
    ("gram", "total += x[a] * y[a]", "total -= x[a] * y[a]"),
    ("potential", "out->potential += (int64_t)", "out->potential -= (int64_t)"),
    ("alignment", "(norm - positive[i])", "(norm + positive[i])"),
    ("margin", "positive[i] - hardest[i]", "hardest[i] - positive[i]"),
]
VECTOR = [
    ("gram", "partial = add(partial,", "partial = subtract(partial,"),
    ("potential", "out->potential += wide_sum(energy)", "out->potential -= wide_sum(energy)"),
    ("alignment", "subtract(broadcast(norm), pos)", "add(broadcast(norm), pos)"),
    ("margin", "subtract(pos, load(hardest + i))", "subtract(load(hardest + i), pos)"),
]
PATHS = {
    "scalar": ("scalar", [], SCALAR),
    "avx2": ("AVX2", ["-DSIMD", "-mavx2"], VECTOR),
    "avx512": ("AVX-512F", ["-DSIMD", "-mavx512f"], VECTOR),
}


def run(compiler, directory):
    source = Path("kernel.c").read_text(encoding="utf-8")
    damaged = directory / "kernel.c"
    binary = directory / "verify"
    killed = 0
    for path, (name, flags, edits) in PATHS.items():
        others = [f"build/{other}.o" for other in PATHS if other != path]
        for field, original, replacement in COMMON + edits:
            if source.count(original) != 1:
                raise SystemExit(f"ambiguous edit: {original}")
            damaged.write_text(source.replace(original, replacement), encoding="utf-8")
            subprocess.run([*compiler, *flags, f"-DKERNEL={path}", "-I.", damaged,
                            "build/check.o", *others, "-o", binary], check=True)
            result = subprocess.run([binary], capture_output=True, text=True, timeout=15)
            diagnostic = rf"{name} {field} mismatch batch=\d+ differing_bits=[1-9]\d*\n"
            if (result.returncode != 1 or result.stdout or
                    not re.fullmatch(diagnostic, result.stderr)):
                raise SystemExit(f"undetected or invalid {name} edit {original}: {result}")
            killed += 1
    print(f"Native source mutations killed={killed}/{sum(len(COMMON + e) for _, _, e in PATHS.values())}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: mutate.py compiler [flags ...]")
    with TemporaryDirectory(dir="build") as temporary:
        run(sys.argv[1:], Path(temporary))
