"""Compile single faults into one ISA at a time and require numerical failures."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OPT = BUILD / "opt"
CORPUS = BUILD / "corpus.bin"

PATHS = {
    "scalar": ("scalar.o", "-DLANES=1", "-fno-tree-vectorize"),
    "avx2": ("avx2.o", "-DLANES=8", "-mavx2"),
    "avx512f": ("avx512.o", "-DLANES=16", "-mavx512f"),
}

EDITS = [
    ("sub(d, b)", "add(d, b)", ["win1", "win2"]),
    ("sub(sum, b)", "add(sum, b)", ["win1", "win2"]),
    ("add(sub(q, r), s)", "sub(sub(q, r), s)", ["win1", "win2"]),
    ("unscale(y.x[1], 1)", "unscale(y.x[1], 2)", ["win1"]),
    ("columns[2].x[j]", "columns[1].x[j]", ["win2"]),
    ("product(a11, minus(b12, b22))", "product(minus(b12, b22), a11)", ["strassen"]),
    ("minus(a21, a11)", "plus(a21, a11)", ["strassen"]),
    ("plus(m3, m5)", "minus(m3, m5)", ["strassen"]),
]


def test_one(job):
    source, path, targets = job
    obj = source.with_suffix("." + path + ".o")
    exe = obj.with_suffix(".bin")
    _, macro, flags = PATHS[path]
    command = sys.argv[1:]
    run([*command, macro, flags, "-c", source, "-o", obj], cwd=ROOT, check=True)
    objects = [obj if p == path else OPT / row[0] for p, row in PATHS.items()]
    run([*command, OPT / "check.o", *objects, "-o", exe], cwd=ROOT, check=True)
    result = run([exe, CORPUS], capture_output=True, text=True)
    expected = [f"MISMATCH {operation} {path}" for operation in targets]
    if result.returncode != 2 or result.stderr.splitlines() != expected:
        raise RuntimeError(f"{exe.name} expected {expected}, got {result}")
    return path


def main():
    if len(sys.argv) == 1:
        raise SystemExit("use the mutations target to pass compiler flags")
    run([OPT / "check", CORPUS], check=True, capture_output=True)
    pristine = (ROOT / "native" / "kernels.c").read_text(encoding="utf-8")
    jobs = []
    with TemporaryDirectory(dir=BUILD) as directory:
        for i, (old, new, operations) in enumerate(EDITS):
            if pristine.count(old) != 1:
                raise ValueError(f"ambiguous edit {old}")
            source = Path(directory) / f"mutant{i}.c"
            source.write_text(pristine.replace(old, new), encoding="utf-8")
            jobs.extend((source, path, operations) for path in PATHS)
        with ThreadPoolExecutor(max_workers=3) as pool:
            killed = list(pool.map(test_one, jobs))
    for path in PATHS:
        if killed.count(path) != len(EDITS):
            raise RuntimeError("incomplete native mutation suite")
        print(f"{path} killed {killed.count(path)}/{len(EDITS)} source mutations")
    print(f"Native mutations killed {len(killed)}/{len(jobs)} (100%)")


if __name__ == "__main__":
    main()
