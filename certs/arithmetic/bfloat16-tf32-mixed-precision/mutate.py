"""Recompile individual arithmetic faults in temporary copies of the C kernels."""

from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

# Mutate exactly one expression per build. Each failure must be the expected
# numerical mismatch on the intended backend. Crashes and build errors fail.
FAULTS = [
    ("scalar", "bits", "x + 0x7fff", "x + 0x8000"),
    ("scalar", "bits", "x + 4095", "x + 4096"),
    ("scalar", "bits", "t = x & ~8191u", "t = x & ~4095u"),
    ("scalar", "bits", "(x >> 16) | 64", "(x >> 16) | 0"),
    ("scalar", "bits", "e = 113;", "e = 114;"),
    ("scalar", "bits", "(126 - e)", "(125 - e)"),
    ("scalar", "math", ">= b->floor", "> b->floor"),
    ("scalar", "math", "<= CAP", "< CAP"),
    ("scalar", "math", "c * b->lo[i]", "a * b->lo[i]"),
    ("scalar", "math", "a * (c * c)", "c * (c * c)"),
    ("scalar", "math", "- 4 * a * c", "- 3 * a * c"),
    ("avx2", "bits", "V8(32767)", "V8(32768)"),
    ("avx2", "bits", "V8(4095)", "V8(4096)"),
    ("avx2", "bits", "x, V8(-8192)", "x, V8(-4096)"),
    ("avx2", "bits", "V8(0x7bff)", "V8(0x7c00)"),
    ("avx2", "bits", "V8(126)", "V8(125)"),
    ("avx2", "math", "_mm256_mul_epi32(f, d)", "_mm256_mul_epi32(f, n)"),
    ("avx2", "math", "_mm256_mul_epi32(c, lo)", "_mm256_mul_epi32(a, lo)"),
    ("avx2", "math", "_mm256_mul_epi32(a, a)", "_mm256_mul_epi32(c, a)"),
    ("avx2", "math", "_mm256_mul_epi32(a, c), 2", "_mm256_mul_epi32(a, c), 1"),
    ("avx512f", "bits", "V16(32767)", "V16(32768)"),
    ("avx512f", "bits", "V16(4095)", "V16(4096)"),
    ("avx512f", "bits", "x, V16(-8192)", "x, V16(-4096)"),
    ("avx512f", "bits", "V16(0x7bff)", "V16(0x7c00)"),
    ("avx512f", "bits", "V16(126)", "V16(125)"),
    ("avx512f", "math", "_mm512_cmpge_epi64_mask", "_mm512_cmpgt_epi64_mask"),
    ("avx512f", "math", "_mm512_mul_epi32(a, hi)", "_mm512_mul_epi32(c, hi)"),
    ("avx512f", "math", "_mm512_mul_epi32(c, c)", "_mm512_mul_epi32(a, c)"),
    ("avx512f", "math", "_mm512_mul_epi32(a, c), 2", "_mm512_mul_epi32(a, c), 1"),
]


def test(tmp, cc):
    sources = {part: Path("native", part + ".c") for part in ("bits", "math", "main")}
    objects = {part: tmp / (part + ".o") for part in sources}
    for part, obj in objects.items():
        run([*cc, "-c", sources[part], "-o", obj], check=True)
    exe = tmp / "verify"
    run([*cc, *objects.values(), "-o", exe], check=True)
    control = run([exe, "boundary"], check=True, capture_output=True, text=True)
    level = control.stdout.splitlines()[0].split("through=")[1]
    levels = ["scalar", "avx2", "avx512f"]
    tested = 0
    for backend, part, old, new in FAULTS:
        if levels.index(backend) > levels.index(level):
            continue
        code = sources[part].read_text(encoding="utf-8")
        if code.count(old) != 1:
            raise RuntimeError(f"ambiguous fault site {old!r}")
        mutated = tmp / "fault.c"
        mutated.write_text(code.replace(old, new), encoding="utf-8")
        others = [obj for name, obj in objects.items() if name != part]
        run([*cc, mutated, *others, "-o", exe], check=True)
        proc = run([exe, "boundary"], capture_output=True, text=True)
        prefix = backend + (" fp" if part == "bits" else " arithmetic mismatch")
        if proc.returncode != 1 or not proc.stderr.lower().startswith(prefix):
            raise RuntimeError(f"unexpected result for {backend} {old!r}: {proc.stderr}")
        tested += 1
    print(f"C source mutations rejected={tested} unsupported={len(FAULTS) - tested}")


if __name__ == "__main__":
    with TemporaryDirectory(dir="build") as directory:
        test(Path(directory), sys.argv[1:] or ["cc", "-std=c11"])
