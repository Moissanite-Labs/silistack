"""Exercise faulty implementations as well as corrupted certificate fields."""

import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory


def mutant(source, original, change):
    if source.count(original) != 1:
        raise RuntimeError(f"expected one mutation site for {original}")
    return source.replace(original, change)


def python_faults(directory):
    checker = runpy.run_path("core.py")
    source = Path("generate.py").read_text(encoding="utf-8")
    path = directory / "mutant.py"
    faults = [
        ("round(weight / step)", "int(weight / step)"),
        ("round(weight / step)", "round(abs(weight) / step)"),
        ("/ (2 ** (bits - 1) - 1)", "/ (2 ** (bits - 1))"),
        ("v / c for v in row", "v * c for v in row"),
        ("loss = sum((a - b) ** 2", "loss = sum(abs(a - b)"),
        ("opt = max(map(abs, w))", "opt = min(map(abs, w)) + abs(w[0])"),
        ("powers[0] / t ** 2", "powers[0] / t"),
    ]
    plans = [(old, new, "groups", checker["verify_group"])
             if old.startswith(("opt", "powers"))
             else (old, new, "matrices", checker["verify_matrix"])
             for old, new in faults]
    grid = runpy.run_path("power.py")["verify"]
    ranges = runpy.run_path("edges.py")["verify"]
    plans.extend([
        ("F(u, 2)**k", "F(u, 2)**(4-k)", "grid_cases", grid),
        ("sse = 32 *", "sse = 31 *", "grid_cases", grid),
        ("q = 2 ** (bits - 1) - 1", "q = 2 ** (bits - 1)", "range_cases", ranges),
        ('"hi": "8192"', '"hi": "8196"', "range_cases", ranges),
    ])
    for old, new, fixture, check in plans:
        path.write_text(mutant(source, old, new), encoding="utf-8")
        module = runpy.run_path(str(path))
        for case in module[fixture]():
            # The generator stores tuples in memory. Match the on-disk schema.
            record = json.loads(json.dumps(case))
            try:
                check(record)
            except ValueError:
                break
        else:
            raise RuntimeError(f"surviving generator mutation at {old}")
    return len(plans)


def native_faults(directory, compiler):
    source = Path("native/scalar.c").read_text(encoding="utf-8")
    path, exe = directory / "mutant.c", directory / "mutant"
    faults = [
        ("q % 2 != 0", "q % 2 == 0"),
        ("return w < 0", "return w > 0"),
        ("in->x[j][i] / s", "in->x[j][i] / (s + 1)"),
        ("hat7 += peak", "hat7 -= peak"),
        ("err * err", "err * err + 1"),
        ("left = larger(left, v)", "left = larger(left, u)"),
        ("u * u * a", "u * u * b"),
        ("a * r * r + b * p * p", "a * p * p + b * r * r"),
    ]
    for old, new in faults:
        path.write_text(mutant(source, old, new), encoding="utf-8")
        subprocess.run([*compiler, "-Inative", str(path), "build/check.o",
                        "build/packed.o", "-o", str(exe)], check=True)
        result = subprocess.run([str(exe)], capture_output=True)
        if result.returncode != 1 or not result.stderr.startswith(b"scalar failed at batch="):
            raise RuntimeError(f"expected arithmetic rejection at {old}, got {result}")
    return len(faults)


if __name__ == "__main__":
    with TemporaryDirectory(dir="build") as tmp:
        root = Path(tmp)
        py = python_faults(root)
        c = native_faults(root, sys.argv[1:])
        print(f"PASS generator_mutants={py} scalar_mutants={c}")
