"""Compile a separate single-fault kernel for each mutation and replay the corpus."""

import argparse
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

BUILD = Path("build")
CORPUS = BUILD / "corpus.bin"
CC = shlex.split(os.environ.get("CC", "cc"))
FLAGS = "-std=c11 -Wall -Wextra -Wpedantic -Werror -pedantic-errors -Inative".split()
TARGET = {"scalar": "-fno-tree-vectorize", "avx2": "-mavx2", "avx512": "-mavx512f"}


def changes(kernel):
    # Three decoder errors. Leave all memory bounds and cursor checks intact.
    yield "symbol", "65535", "65534"
    if kernel == "scalar":
        yield "frequency", "slot >> 16", "slot >> 17"
        yield "refill", "y << r->bits", "y << (r->bits - 1)"
        yield "division", "x[i] / f[i]", "x[i] / (f[i] + 1u)"
        yield "scale", "<< m)", "<< (m + 1))"
        yield "residue", "c[i] + x[i]", "c[i] - x[i]"
    else:
        yield "frequency", "srli_epi32(slot, 24)", "srli_epi32(slot, 25)"
        yield "refill", "(int)r->bits)", "(int)r->bits - 1)"
        yield "division", "bit < 32", "bit < 31"
        yield "scale", "(int)m)", "(int)m + 1)"
        load = "load8(c + i)" if kernel == "avx2" else "_mm512_loadu_si512(c)"
        yield "residue", f"add_epi32({load}, rem)", f"sub_epi32({load}, rem)"


def check_fault(directory, mode, options, kernel, fault, before, after):
    name = f"{kernel}-{fault}"
    source = (Path("native") / f"{kernel}.c").read_text(encoding="utf-8")
    if source.count(before) != 1:
        raise ValueError(f"{name} needs a unique mutation site")
    exe = directory / name
    mutant = exe.with_suffix(".c")
    mutant.write_text(source.replace(before, after), encoding="utf-8")
    objects = [mode / f"{unit}.o" for unit in ("replay", *TARGET) if unit != kernel]
    subprocess.run([*CC, *FLAGS, *options, TARGET[kernel], mutant, *objects, "-o", exe], check=True)
    result = subprocess.run([exe, CORPUS], capture_output=True, timeout=60)
    if result.returncode != 1 or not result.stderr.startswith(b"mismatch: "):
        raise RuntimeError(f"{name} failed to produce a mismatch "
                           f"(status {result.returncode}, stderr {result.stderr[:200]!r})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitizers", help="flags matching the instrumented build")
    flags = parser.parse_args().sanitizers
    mode = BUILD / "san" if flags else BUILD
    options = shlex.split(flags) if flags else ["-O3"]
    subprocess.run([mode / "replay", CORPUS], check=True, stdout=subprocess.DEVNULL)
    with TemporaryDirectory(dir=BUILD) as directory, ThreadPoolExecutor(max_workers=3) as jobs:
        runs = [jobs.submit(check_fault, Path(directory), mode, options, kernel, *fault)
                for kernel in TARGET for fault in changes(kernel)]
        for run in runs:
            run.result()
    kind = "sanitised" if flags else "optimised"
    print(f"Native mutations killed {len(runs)}/{len(runs)} ({kind})")


if __name__ == "__main__":
    main()
