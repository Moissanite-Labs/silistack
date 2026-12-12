"""Change one source expression at a time and require a numerical rejection."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory


PYTHON = [sys.executable, "-I", "-O", "-B", "-W", "error"]

GENERATOR = [
    ("Q(sum(a), n)", "Q(sum(a), n + 1)"),
    ("a[(n - 1) // 2]", "a[n // 2]"),
    ("sum(map(abs, r[1:]))", "sum(map(abs, r))"),
    ("sum(magnitudes[:-1])", "sum(magnitudes[1:])"),
    ("x - Q(1, 2)", "x - Q(1, 3)"),
    ("two_thirds=16", "two_thirds=15"),
    ("xbar - ybar / slope", "xbar + ybar / slope"),
    ("max(0, x - threshold)", "max(0, x + threshold)"),
    ("min(0, x + threshold)", "min(0, x - threshold)"),
    ("shrink(x, Q(1, beta))", "shrink(x, beta)"),
    ("[v - a for v, a", "[v + a for v, a"),
    ("Q(len(w)*beta, 2)", "Q(len(w)*beta, 3)"),
    ("Q(beta, 2) * (x - a)**2", "beta * (x - a)**2"),
    ("round(x / step)", "int(x / step + Q(1, 2))"),
    ("Q(32, g)", "Q(16, g)"),
    ("Q(64, 256*g)", "Q(32, 256*g)"),
]

SCALAR = [
    ("4 * (i % 2)", "4 * ((i + 1) % 2)"),
    ("sum += g->x[i]", "sum -= g->x[i]"),
    ("r[i] + t;", "r[i] - t;"),
    ("next += e[i] - r[i];", "next -= e[i] - r[i];"),
]

SIMD = [
    ("_mm_srli_epi16(bytes, 4)", "_mm_srli_epi16(bytes, 3)"),
    ("set1_epi32(15)", "set1_epi32(7)"),
    ("residual, clipped", "clipped, residual"),
    ("GROUP * g->bias - ", "GROUP * g->bias + "),
]


def mutate(source, target, old, new):
    code = source.read_text(encoding="utf-8")
    if code.count(old) != 1:
        raise SystemExit(f"mutation site missing or ambiguous in {source}: {old}")
    target.write_text(code.replace(old, new), encoding="utf-8")


def rejection(command, evidence, label):
    run = subprocess.run(command, capture_output=True, text=True)
    if run.returncode != 1 or evidence not in run.stderr:
        raise SystemExit(f"no valid rejection for {label}\n{run.stdout}{run.stderr}")


def python_mutants(tmp):
    generator = tmp / "generate.py"
    for old, new in GENERATOR:
        mutate(Path("proofs/generate.py"), generator, old, new)
        subprocess.run([*PYTHON, generator, "--write", tmp], check=True, stdout=subprocess.DEVNULL)
        rejection([*PYTHON, "proofs/verify.py", tmp / "certificates"],
                  "certificate rejected:", old)
    print(f"Python source mutations killed: {len(GENERATOR)}/{len(GENERATOR)} (100%)", flush=True)


def native_mutants(tmp):
    cc = shlex.split(os.environ["CC"])
    flags = shlex.split(os.environ["HQQ_FLAGS"])
    variants = {"scalar": ("-fno-tree-vectorize", SCALAR),
                "avx2": ("-mavx2", SIMD), "avx512f": ("-mavx512f", SIMD)}
    source, obj, exe = tmp / "kernel.c", tmp / "kernel.o", tmp / "verify"
    count = 0
    for name, (isa, replacements) in variants.items():
        others = [f"build/{k}.o" for k in variants if k != name]
        for old, new in replacements:
            mutate(Path(f"native/{name}.c"), source, old, new)
            subprocess.run([*cc, *flags, "-O3", isa, "-Inative", "-c", source, "-o", obj],
                           check=True)
            subprocess.run([*cc, "build/verify.o", *others, obj, "-o", exe], check=True)
            rejection([exe], "mismatch in group", f"{name} {old}")
            count += 1
    print(f"Native source mutations killed: {count}/{count} (100%)")


if __name__ == "__main__":
    with TemporaryDirectory(dir="build") as directory:
        python_mutants(Path(directory))
        native_mutants(Path(directory))
