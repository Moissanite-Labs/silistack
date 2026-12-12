"""Compile independent kernel mutants and exercise restricted CPU dispatch."""

from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


# Each edit must trigger a mismatch in one particular output field.
FAULTS = (
    ("scalar", 1, "y < b->local[k]", "y <= b->local[k]"),
    ("scalar", 2, "d < b->width[k]", "d <= b->width[k]"),
    ("scalar", 5, "w * (w - 1)", "w * (w + 1)"),
    ("avx2", 0, "_mm256_sub_epi64(LOAD4(b->score)", "_mm256_add_epi64(LOAD4(b->score)"),
    ("avx2", 3, "LOAD4(b->layers), _mm256_sub_epi64", "LOAD4(b->layers), _mm256_add_epi64"),
    ("avx2", 6, "_mm256_add_epi64(gap, one)", "_mm256_sub_epi64(gap, one)"),
    ("avx512f", 1, "_mm512_cmplt_epi64_mask(y", "_mm512_cmple_epi64_mask(y"),
    ("avx512f", 3, "_mm512_cmple_epi64_mask(d", "_mm512_cmplt_epi64_mask(d"),
    ("avx512f", 4, "_mm512_add_epi64(s, one)", "_mm512_sub_epi64(s, one)"),
)


def edit(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"expected one occurrence of {old!r}")
    return source.replace(old, new)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("supply a compiler and its flags")
    baseline = subprocess.check_output(["build/verify"], text=True)
    engines = re.match(r"native PASS engines=([a-z0-9,]+) ", baseline)
    if not engines or "scalar" not in engines[1].split(","):
        raise RuntimeError(f"unexpected baseline {baseline!r}")
    available = engines[1].split(",")
    source = Path("native/kernels.c").read_text(encoding="utf-8")
    rejected = fallbacks = 0
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernels.c"
        exe = Path(tmp) / "verify"
        command = [*sys.argv[1:], "-O2", "-Inative", "native/verify.c", path, "-o", exe]

        def run(code):
            path.write_text(code, encoding="utf-8")
            subprocess.run(command, check=True)
            return subprocess.run([exe], capture_output=True, text=True, timeout=30)

        for engine, field, old, new in FAULTS:
            if engine not in available:
                continue
            result = run(edit(source, old, new))
            expected = rf"FAIL {engine} field={field} lane=\d+ got=-?\d+ expected=-?\d+\n"
            if result.returncode != 1 or not re.fullmatch(expected, result.stderr):
                raise RuntimeError(f"wrong outcome for {old!r} {result}")
            rejected += 1

        # Disable features only. Never enable an instruction unsupported by the host.
        for index, engine in enumerate(available[:-1]):
            restricted = source
            for higher in available[index + 1:]:
                restricted = edit(restricted, f'__builtin_cpu_supports("{higher}")', "0")
            result = run(restricted)
            expected = f"native PASS engines={','.join(available[:index+1])} dispatch={engine} "
            if result.returncode or result.stderr or not result.stdout.startswith(expected):
                raise RuntimeError(f"wrong fallback to {engine} {result}")
            fallbacks += 1
    print(f"PASS native source mutants rejected={rejected} skipped={len(FAULTS)-rejected} "
          f"fallbacks={fallbacks}")


if __name__ == "__main__":
    main()
