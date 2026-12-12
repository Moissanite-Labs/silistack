"""Build one faulty object at a time and require a differential rejection."""

from pathlib import Path
import os
import subprocess


# The third field selects the expected failure, so an unrelated error cannot
# count as detection. Each edit must have exactly one source location.
MUTATIONS = (
    ("scalar", "inverted row count", "matches", "rows - (unsigned)__builtin_popcountll(diff);",
     "(unsigned)__builtin_popcountll(diff);", "static int min32(", "static int min64("),
    ("scalar", "truncate hash", "matches", "(a[i] != b[i])",
     "((uint32_t)a[i] != (uint32_t)b[i])", "static uint64_t differences64(", "static int min32("),
    ("scalar", "drop last row", "MinHash bands", " + ~high) | diff", " + ~high) | (diff & ~high)"),
    ("scalar", "ignore high bits", "distance", "__builtin_popcountll(diff)",
     "__builtin_popcountll((uint32_t)diff)", "static int sim(", "/* A 128-"),
    ("scalar", "allow partial wide band", "SimHash bands", "bands[i + j] &=", "bands[i + j] |="),
    ("avx2", "lose 32-bit lane", "matches", "255 ^", "127 ^"),
    ("avx2", "lose 64-bit lane", "matches", "15 ^", "7 ^"),
    ("avx2", "shift nibble", "distance", "_mm256_srli_epi16(x, 4)", "_mm256_srli_epi16(x, 3)"),
    ("avx2", "miss upper word", "distance", "_mm_srli_si128(pair, 8)", "_mm_srli_si128(pair, 7)"),
    ("avx2", "skip band carry", "SimHash bands", "_mm256_or_si256(x, sum)", "_mm256_and_si256(x, sum)"),
    ("avx512f", "invert 32-bit comparison", "matches", "cmpneq_epi32_mask", "cmpeq_epi32_mask"),
    ("avx512f", "invert 64-bit comparison", "matches", "cmpneq_epi64_mask", "cmpeq_epi64_mask"),
    ("avx512f", "drop nibble bit", "distance", "0x0f0f0f0f", "0x07070707"),
    ("avx512f", "cross signature boundary", "distance", "_MM_SHUFFLE(2, 3, 0, 1)",
     "_MM_SHUFFLE(1, 0, 3, 2)"),
    ("avx512f", "invert hit mask", "SimHash bands", "sum, low, 0x01", "sum, low, 0xfe"),
    ("avx512f", "tail ignores low bit", "distance", "a[i + j] ^ b[i + j]",
     "(a[i + j] ^ b[i + j]) >> 1"),
)

NAMES = {"scalar": "scalar", "avx2": "AVX2", "avx512f": "AVX-512F"}


def patch(source, old, new, start=None, stop=None):
    left = source.index(start) if start else 0
    right = source.index(stop, left) if stop else len(source)
    region = source[left:right]
    if region.count(old) != 1:
        raise ValueError(f"ambiguous edit: {old}")
    return source[:left] + region.replace(old, new) + source[right:]


def main():
    source = Path("kernels.c").read_text(encoding="ascii")
    env = os.environ.copy()
    # These nested builds are serial. No jobserver descriptors are inherited.
    env.pop("MAKEFLAGS", None)
    env.pop("MFLAGS", None)
    for backend, label, field, *edit in MUTATIONS:
        Path("build/mutant.c").write_text(patch(source, *edit), encoding="ascii")
        subprocess.run(["make", "-s", "--no-print-directory", "mutant", f"BACKEND={backend}"],
                       check=True, env=env, timeout=60)
        result = subprocess.run(["./build/mutant"], text=True, capture_output=True, timeout=30)
        expected = f"mismatch {NAMES[backend]} {field} corpus="
        if result.returncode != 2 or not result.stderr.startswith(expected):
            raise RuntimeError(f"{backend} {label}: expected {expected}, "
                               f"got {result.returncode} {result.stderr!r}")
    total = len(MUTATIONS)
    print(f"Native mutations killed: {total}/{total} (100%)")


if __name__ == "__main__":
    main()
