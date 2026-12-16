"""Rebuild one kernel at a time. Only a mismatch in the target field counts."""

from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


BUILD = Path("../build")
ISA = {"scalar": [], "avx2": ["-mavx2"], "avx512": ["-mavx512f"]}
FIELDS = ("advantage", "clip", "dual", "outside", "clipped", "active")
EDITS = {
    "scalar": (
        ("+ p * next", "- p * next"),
        ("raw < bounded", "raw > bounded"),
        ("value < cap * a", "value > cap * a"),
        ("r < lo || r > hi", "r < lo || r >= hi"),
        ("raw > bounded;", "raw >= bounded;"),
        ("a > 0 && r < hi", "a > 0 && r <= hi"),
    ),
    "avx2": (
        ("_mm256_add_epi32(residual", "_mm256_sub_epi32(residual"),
        ("_mm256_min_epi32(raw", "_mm256_max_epi32(raw"),
        ("_mm256_max_epi32(value", "_mm256_min_epi32(value"),
        ("out = _mm256_or_si256", "out = _mm256_and_si256"),
        ("_mm256_cmpgt_epi32(raw, value)", "_mm256_cmpgt_epi32(value, raw)"),
        ("_mm256_cmpgt_epi32(hi, r)", "_mm256_cmpgt_epi32(r, hi)"),
    ),
    "avx512": (
        ("_mm512_add_epi32(residual", "_mm512_sub_epi32(residual"),
        ("(r, reduced, edge)", "(edge, reduced, r)"),
        ("_mm512_mask_max_epi32", "_mm512_mask_min_epi32"),
        ("below | above", "below & above"),
        ("(reduced, one)", "(above, one)"),
        ("neg & _mm512_cmpgt_epi32_mask", "neg & _mm512_cmplt_epi32_mask"),
    ),
}


def test(cc, flags, tmp, kernel, field, edit):
    before, after = edit
    source = Path(kernel + ".c").read_text(encoding="utf-8")
    if source.count(before) != 1:
        raise ValueError(f"ambiguous source edit for {kernel} {field}")
    mutant = tmp / "mutant.c"
    mutant.write_text(source.replace(before, after), encoding="utf-8")
    obj = tmp / "mutant.o"
    exe = tmp / "run"
    normal = [BUILD / (name + ".o") for name in ("driver", "domain", *ISA)
              if name != kernel]
    subprocess.run([*cc, *flags, *ISA[kernel], "-I.", "-c", mutant, "-o", obj],
                   check=True)
    subprocess.run([*cc, *normal, obj, "-o", exe], check=True)
    result = subprocess.run([exe, "verify"], capture_output=True, text=True, timeout=30)
    if result.returncode != 1 or not result.stderr.startswith(f"MISMATCH {field} "):
        raise RuntimeError(f"undetected or invalid mutant {kernel} {field}: {result}")


def main():
    cc, flags = shlex.split(sys.argv[1]), sys.argv[2:]
    killed = 0
    with tempfile.TemporaryDirectory(dir=BUILD) as scratch:
        for kernel in ISA:
            for field, edit in zip(FIELDS, EDITS[kernel], strict=True):
                test(cc, flags, Path(scratch), kernel, field, edit)
                killed += 1
    print(f"native source mutations killed: {killed}/{len(ISA) * len(FIELDS)} (100%)")


if __name__ == "__main__":
    main()
