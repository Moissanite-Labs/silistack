"""Recompile one faulty translation unit at a time and require an oracle mismatch."""

import os
from pathlib import Path
import subprocess
import tempfile

BUILD = Path("../build")
SCALAR = (
    ("key", "t / b->group", "0"),
    ("key", "b->q[j]", "b->q[0]"),
    ("key", "code(row, j);", "(code(row, j) ^ 1);"),
    ("value", "b->value_z[m]", "b->value_z[0]"),
    ("value", "b->weights[t]", "b->weights[0]"),
    ("value", "z + s * code(row, j)", "z - s * code(row, j)"),
)
SIMD = (
    ("key", "splat(3)", "splat(1)"),
    ("key", "load(b->key_s + base + j)", "load(b->key_s + j)"),
    ("key", "sum += b->q[j] * key", "sum -= b->q[j] * key"),
    ("value", "b->value_z[m]", "b->value_z[0]"),
    ("value", "b->weights[t]", "b->weights[0]"),
    ("value", "mul(splat(s), c)", "mul(splat(-s), c)"),
)


def test_fault(unit, kernel, source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"ambiguous or missing edit for {unit} {old}")
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        target = Path(tmp)
        (target / "mutant.c").write_text(source.replace(old, new), encoding="utf-8")
        env = os.environ.copy()
        env.pop("MAKEFLAGS", None)
        subprocess.run(
            ["make", "-s", "--no-print-directory", "build-mutant",
             f"UNIT={unit}", f"DEST={target}"], check=True, env=env,
        )
        result = subprocess.run(
            [target / "mutant", "verify", BUILD / "blocks.bin"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if result.returncode != 2 or not result.stderr.startswith(f"mismatch {unit} {kernel} "):
            raise RuntimeError(f"undetected or invalid fault in {unit} {old} -> {new}: {result}")


def main():
    killed = 0
    for unit, edits in (("scalar", SCALAR), ("avx2", SIMD), ("avx512f", SIMD)):
        source = Path(unit + ".c").read_text(encoding="utf-8")
        if unit != "scalar":
            loops = Path("simd.inc").read_text(encoding="utf-8")
            source = source.replace('#include "simd.inc"', loops)
        for kernel, old, new in edits:
            test_fault(unit, kernel, source, old, new)
            killed += 1
    print(f"native mutations killed {killed}/{len(SCALAR) + 2 * len(SIMD)}")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
