"""Rebuild individual translation units. Crashes and build errors fail the test."""
from pathlib import Path
import subprocess
import sys
import tempfile


# Each tuple gives the translation unit, one unique substitution and the
# diagnostic required from the ordinary verifier on unmodified evidence.
EDITS = [
    ("quant", "rem == half && (q & 1)", "rem == half && !(q & 1)", "C11 mismatch"),
    ("quant", "if (mag > INF32)", "if (mag >= INF32)", "C11 mismatch"),
    ("quant", "mag <= half_step", "mag < half_step", "C11 mismatch"),
    ("quant", "q = (cap + !sat)", "q = (cap + sat)", "C11 mismatch"),
    ("quant", "mag > limit ? ABOVE_MAX", "mag > limit + 1 ? ABOVE_MAX", "C11 mismatch"),
    ("quant", "_mm256_sub_epi32(half, one)", "_mm256_sub_epi32(half, zero)", "AVX2 mismatch"),
    ("quant", "_mm256_set1_epi32(128)", "_mm256_set1_epi32(0)", "AVX2 mismatch"),
    ("quant", "_mm256_cmpgt_epi32(q, cap)", "_mm256_cmpgt_epi32(q, one)", "AVX2 mismatch"),
    ("quant", "_mm256_set1_epi32(FLUSHED)", "_mm256_set1_epi32(0)", "AVX2 mismatch"),
    ("quant", "n -= 8;\n    }\n    if (n)", "n -= 8;\n    }\n    if (n > 1)", "AVX2 mismatch"),
    ("quant", "_mm512_cmpgt_epi32_mask(q, cap)", "_mm512_cmpge_epi32_mask(q, cap)",
     "AVX-512F mismatch"),
    ("quant", "_mm512_set1_epi32(FLUSHED)", "_mm512_set1_epi32(ABOVE_MAX)", "AVX-512F mismatch"),
    ("quant", "_mm512_add_epi32(num, adj)", "_mm512_sub_epi32(num, adj)", "AVX-512F mismatch"),
    ("quant", "_mm512_set1_epi32(RNE_OVERFLOW + !sat)", "_mm512_set1_epi32(RNE_OVERFLOW + sat)",
     "AVX-512F mismatch"),
    ("quant", "n -= 16;\n    }\n    if (n)", "n -= 16;\n    }\n    if (n > 1)", "AVX-512F mismatch"),
    ("history", "ring[cursor] = amax;", "ring[cursor] = seed;", "wrong delayed maximum"),
    ("history", "(cursor + 1) % window", "(cursor + 2) % window", "wrong delayed maximum"),
    ("history", "peak << margin", "peak << (margin + 1)", "wrong reduced scale"),
    ("history", "peak ? limit : 1", "peak ? limit : 2", "wrong reduced scale"),
    ("history", "scaled > limit * den", "scaled >= limit * den", "wrong saturating result"),
    ("history", "boundary && (mid & 1u)", "boundary && !(mid & 1u)", "wrong saturating result"),
    ("history", "code > last ? last : code", "code", "wrong saturating result"),
    ("history", "significand |= 1u", "significand |= 0u", "history batch disagreement"),
    ("verify", "volatile float product = x * inv", "volatile float product = x / s",
     "rejected fixture"),
]


def exercise(work, command, label):
    sources = {unit: Path("native", unit + ".c") for unit in ("history", "quant", "verify")}
    objects = {unit: work / (unit + ".o") for unit in sources}

    def compile_unit(src, obj):
        subprocess.run([*command, "-Inative", "-c", src, "-o", obj], check=True, timeout=90)

    def execute(parts):
        exe = work / "test"
        subprocess.run([*command, *parts.values(), "-o", exe], check=True, timeout=90)
        return subprocess.run([exe, "build/batch.bin", "build/history.bin"],
                              capture_output=True, text=True, timeout=60)

    for unit, src in sources.items():
        compile_unit(src, objects[unit])
    control = execute(objects)
    if control.returncode or control.stderr or "0 differing bits" not in control.stdout:
        raise RuntimeError(f"{label} positive control failed {control.stderr}")
    variant = work / "mutant.c"
    replacement = work / "mutant.o"
    for unit, old, new, diagnostic in EDITS:
        text = sources[unit].read_text(encoding="utf-8")
        if text.count(old) != 1 or old == new:
            raise RuntimeError(f"ambiguous edit {old!r}")
        variant.write_text(text.replace(old, new), encoding="utf-8")
        compile_unit(variant, replacement)
        run = execute({**objects, unit: replacement})
        if (run.returncode != 1 or diagnostic not in run.stderr or
                "Sanitizer" in run.stderr or "runtime error:" in run.stderr):
            raise RuntimeError(f"{label} {old!r} returned {run.returncode}, "
                               f"expected {diagnostic!r}, got {run.stderr!r}")
    print(f"Native {label} mutations killed {len(EDITS)}/{len(EDITS)}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        exercise(Path(temp), sys.argv[2:], sys.argv[1])
