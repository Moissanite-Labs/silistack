"""Compile nine independent faults, counting only observed numerical mismatches."""

from pathlib import Path
from shlex import split
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory


# Each tuple targets a distinct implementation and operation.
FAULTS = {
    "scalar": (
        ("scalar.c", "code % 3 - 1", "1 - code % 3"),
        ("scalar.c", "sum -= x[j + t]", "sum += x[j + t]"),
        ("internal.h", "table[i] -= value", "table[i] += value"),
    ),
    "avx2": (
        ("avx2.c", "load_words(shifts + j)", "load_words(shifts)"),
        ("avx2.c", "_mm256_add_epi32(acc, _mm256_sign_epi32(x, sign))",
         "_mm256_sub_epi32(acc, _mm256_sign_epi32(x, sign))"),
        ("avx2.c", "_mm256_sub_epi32(neg, pos)", "_mm256_sub_epi32(pos, neg)"),
    ),
    "avx512": (
        ("avx512.c", "_mm512_sub_epi32(_mm512_and", "_mm512_add_epi32(_mm512_and"),
        ("avx512.c", "_mm512_mask_sub_epi32(acc, neg, acc, x)",
         "_mm512_mask_add_epi32(acc, neg, acc, x)"),
        ("avx512.c", "_mm512_mask_add_epi32(acc, pos, acc, last)",
         "_mm512_mask_sub_epi32(acc, pos, acc, last)"),
    ),
}


def run_fault(directory, objects, compiler, engine, fault, label):
    target, old, new = fault
    source = f"{engine}.c"
    copyfile(Path("native", source), directory.joinpath(source))
    original = Path("native", target).read_text(encoding="utf-8")
    if original.count(old) != 1:
        raise ValueError(f"ambiguous fault site in {target}")
    directory.joinpath(target).write_text(original.replace(old, new), encoding="utf-8")
    other = [objects.joinpath(f"{name}.o") for name in FAULTS if name != engine]
    exe = directory.joinpath("check")
    subprocess.run([*compiler, directory.joinpath(source), *other, objects.joinpath("check.o"),
                    "-o", exe], check=True)
    with Path("build/vectors.txt").open("rb") as corpus:
        result = subprocess.run([exe], stdin=corpus, capture_output=True, check=False)
    if (result.returncode != 1 or len(result.stderr.splitlines()) != 1
            or not result.stderr.startswith(f"mismatch: {label} ".encode())):
        raise ValueError(f"expected a detected arithmetic fault in {target}: {result.stderr!r}")


def main():
    _, build, cc, flags, *options = sys.argv
    killed = 0
    for (engine, faults), label, isa in zip(
            FAULTS.items(), ("scalar", "AVX2", "AVX-512F"), options, strict=True):
        compiler = split(cc) + split(flags) + split(isa)
        for fault in faults:
            with TemporaryDirectory(dir="build") as work:
                run_fault(Path(work), Path(build), compiler, engine, fault, label)
            killed += 1
    if killed != 9:
        raise ValueError("incomplete kernel mutation suite")
    print(f"Native arithmetic mutations killed: {killed}/9 (unpack, GEMV and LUT4).")


if __name__ == "__main__":
    main()
