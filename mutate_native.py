"""Compile one faulty kernel at a time and require a specific mismatch."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
CC = shlex.split(os.environ.get("CC", "cc"))
FLAGS = ("-O3 -std=c11 -Werror -Wall -Wextra -Wpedantic -Wconversion "
         "-Wshadow -Wstrict-prototypes").split()
BACKENDS = (
    ("scalar", "scalar.o", "-fno-tree-vectorize"),
    ("AVX2", "avx2.o", "-mavx2"),
    ("AVX-512F", "avx512.o", "-mavx512f"),
)
ENERGY = "squared peak or energy"
# Both SIMD paths compile the same multiplication loop in separate objects.
NEGATE_PRODUCT = ("apply", "ADD(sums[k], MUL(value, row))", "SUB(sums[k], MUL(value, row))")
CASES = (
    (0, "FWHT", "x[j] - x[j + 1]", "x[j] + x[j + 1]"),
    (0, "apply", "y[j] += x[i]", "y[j] -= x[i]"),
    (0, ENERGY, "result.energy += square", "result.energy += square + 1"),
    (0, ENERGY, "square > result.peak2", "square < result.peak2"),
    (1, "FWHT", "_mm256_shuffle_epi32(v, 0xb1)", "_mm256_shuffle_epi32(v, 0xb0)"),
    (1, *NEGATE_PRODUCT),
    (1, ENERGY, "_mm256_mul_epi32(odd, odd)", "_mm256_mul_epi32(v, odd)"),
    (1, ENERGY, "_mm256_max_epi32(peak,", "_mm256_min_epi32(peak,"),
    (2, "FWHT", "0xaaaa", "0xaaab"),
    (2, *NEGATE_PRODUCT),
    (2, ENERGY, "_mm512_mul_epi32(odd, odd)", "_mm512_mul_epi32(v, odd)"),
    (2, ENERGY, "_mm512_max_epi32(peak,", "_mm512_min_epi32(peak,"),
)


def test(directory):
    source = (ROOT / "native" / "kernels.c").read_text(encoding="utf-8")
    objects = [BUILD / name for _, name, _ in BACKENDS]
    binary = directory / "check"
    link = [*CC, "-o", binary, BUILD / "check.o"]
    subprocess.run([*link, *objects], check=True)
    subprocess.run([binary], check=True, stdout=subprocess.DEVNULL)

    for kind, operation, original, replacement in CASES:
        name, _, flag = BACKENDS[kind]
        if source.count(original) != 1 or original == replacement:
            raise ValueError(f"Expected one distinct edit for {name} {operation}")
        edited = directory / "kernels.c"
        edited.write_text(source.replace(original, replacement), encoding="utf-8")
        parts = objects.copy()
        parts[kind] = directory / "mutant.o"
        subprocess.run([*CC, *FLAGS, flag, f"-DKIND={kind}", "-I", ROOT / "native",
                        "-c", edited, "-o", parts[kind]], check=True)
        subprocess.run([*link, *parts], check=True)
        result = subprocess.run([binary], capture_output=True, text=True)
        expected = f"{operation} mismatch in {name} "
        if result.returncode != 1 or expected not in result.stderr:
            raise RuntimeError(f"Expected {expected}with exit 1, "
                               f"got exit {result.returncode} and {result.stderr!r}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        test(Path(work))
    print(f"Native mutations killed {len(CASES)}/{len(CASES)}")
