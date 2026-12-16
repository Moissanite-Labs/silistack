"""Compile faulty kernels in isolation. A build failure never counts as detection."""

import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
CHANGES = (
    ("scalar", "return code < 128 ? x : -x;", "return code < 128 ? x : x;", "decode["),
    ("scalar", "rem == half && (q & 1)", "rem == half && !(q & 1)", "encode["),
    ("scalar", "sum += x * y;", "sum += (uint32_t)(x * y);", "dot grid["),
    ("scalar", "acc) * 512 + x * y;", "acc) * 512 + x * y + 1;", "sequential["),
    ("avx2", "if (_mm256_movemask_epi8(invalid))",
     "if (!_mm256_movemask_epi8(invalid))", "dot status["),
    ("avx512f", "_mm512_min_epu64(code, cap)", "_mm512_max_epu64(code, cap)", "encode["),
)


def main(cc):
    original = (NATIVE / "engine.c").read_text(encoding="ascii")
    baseline = subprocess.run([ROOT / "build" / "check"], text=True, capture_output=True, check=True)
    available = {line.split()[1] for line in baseline.stdout.splitlines() if line.startswith("PASS ")}
    if "scalar" not in available:
        sys.exit("FAIL no scalar baseline")
    caught = 0
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        code = Path(tmp) / "engine.c"
        exe = Path(tmp) / "mutant"
        for backend, before, after, diagnostic in CHANGES:
            if backend not in available:
                continue
            if original.count(before) != 1:
                sys.exit(f"FAIL ambiguous mutation {before}")
            code.write_text(original.replace(before, after), encoding="ascii")
            flags = ["-DFP8_SCALAR_ONLY"] if backend == "scalar" else []
            subprocess.run([*cc, *flags, "-I", NATIVE, code, ROOT / "build" / "check.o",
                            "-o", exe], check=True)
            result = subprocess.run([exe], text=True, capture_output=True, check=False)
            if (result.returncode != 1 or not result.stderr.startswith(diagnostic)
                    or f"native verification failed for {backend}" not in result.stderr):
                sys.exit(f"FAIL unexpected result for {before} ({result.returncode}) {result.stderr}")
            caught += 1
    print(f"native mutations PASS  source={caught} unavailable={len(CHANGES) - caught}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["cc"])
