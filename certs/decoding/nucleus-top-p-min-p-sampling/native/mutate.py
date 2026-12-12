"""Compile single edits to the real kernels and require the intended discrepancy."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
DEFAULT = ["cc", "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
           "-O3", "-fno-tree-vectorize"]


def edits():
    # The scalar path runs first, including for the shared cutoff arithmetic.
    yield "scalar Top-p", "sum >= target", "sum > target"
    yield "scalar Min-p", "w[i] >= limit", "w[i] > limit"
    yield "scalar Min-p", "peak * num + den - 1", "peak * num"
    yield "scalar Min-p", "(uint64_t)peak", "(uint32_t)peak"
    tail = "w[i];\n    return sum;"
    yield "scalar mass", tail, "(uint16_t)" + tail
    yield "scalar inverse CDF", "scalar_nucleus(w, n, draw + 1)", "scalar_nucleus(w, n, draw)"

    for path, lanes in (("AVX2", 8), ("AVX-512F", 16)):
        fold = f"fold{lanes}(s)"
        yield f"{path} mass", fold + " + scalar_mass(w + i, n - i)", fold
        search = f"nucleus{lanes}(w, n, draw"
        yield f"{path} inverse CDF", search + " + 1)", search + ")"
        block = f"mass{lanes}(w + i, {8 * lanes})"
        yield f"{path} Top-p", block, f"mass{lanes}(w + i, {8 * lanes - 1})"
        guard = block + ";\n        if (block >= target)"
        yield f"{path} Top-p", guard, guard.replace(">=", ">")

    yield "AVX2 Min-p", "_mm256_min_epu32", "_mm256_min_epi32"
    yield "AVX2 Min-p", "__builtin_ctz(below) / 4", "__builtin_ctz(below) / 8"
    yield "AVX-512F Min-p", "_mm512_cmplt_epu32_mask", "_mm512_cmplt_epi32_mask"
    yield "AVX-512F Min-p", "_mm512_cmplt_epu32_mask", "_mm512_cmple_epu32_mask"


def test(compiler, folder):
    original = (HERE / "kernels.c").read_text(encoding="utf-8")
    driver = folder / "check.o"
    subprocess.run([*compiler, "-c", HERE / "check.c", "-o", driver], check=True)

    def build(name, code):
        source = folder / (name + ".c")
        exe = folder / name
        source.write_text(code, encoding="utf-8")
        subprocess.run([*compiler, "-I", HERE, source, driver, "-o", exe], check=True)
        return exe

    baseline = subprocess.run([build("baseline", original)], check=True,
                              stdout=subprocess.PIPE, text=True, timeout=60)
    if not baseline.stdout.rstrip().endswith(", 0 differing bits"):
        raise RuntimeError("missing baseline verification")

    def check(item):
        index, (operation, before, after) = item
        if original.count(before) != 1 or before == after:
            raise ValueError(f"expected a single edit of {before!r}")
        exe = build(f"mutant-{index}", original.replace(before, after))
        run = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        if run.returncode != 1 or not run.stderr.startswith(operation + " mismatch on row "):
            raise RuntimeError(f"expected {operation} mismatch for {before!r} to {after!r}, "
                               f"exit {run.returncode}\n{run.stdout}{run.stderr}")

    cases = list(edits())
    with ThreadPoolExecutor(max_workers=4) as pool:
        killed = sum(1 for _ in pool.map(check, enumerate(cases)))
    print(f"Native source mutations killed {killed}/{len(cases)} (100%)")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        test(sys.argv[1:] or DEFAULT, Path(directory))
