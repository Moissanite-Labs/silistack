"""Run isolated source mutations against known-good certificates and fixtures."""

import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
# Each mutant must trip the intended check. A crash or build failure fails the suite.
PYTHON = {
    "frames": [
        ("simplex-3", "Q(m - d, d * (m - 1))", "Q(m - d, d * m)", "Welch decomposition"),
        ("generic", "energy - m * (m - d)", "energy + m * (m - d)", "frame defect"),
        ("two-bases", "tight and equiangular", "tight or equiangular", "attainment equivalence"),
    ],
    "recovery": [
        ("mixed-bases", "if j != i), reverse=True", "if j != i), reverse=False",
         "squared Babel function"),
        ("large-range", "scores = self.encode(residual)", "scores = self.encode(self.x)",
         "orthogonality"),
        ("equal-pair", "max(range(self.m), key=", "max(reversed(range(self.m)), key=",
         "wrong OMP selection"),
        ("triple", "signs = [Q(1)]", "signs = [Q(-1)]", "dual witness"),
        ("singleton", "y > tau else Q(0)", "y > tau * self.c else Q(0)", "JumpReLU scores"),
        ("orthogonal", "z - lam / self.c", "z - lam", "shrunk coefficients"),
        ("tight-union", "y > lam else Q(0)", "y > 0 else Q(0)", "unbiased threshold and top-k codes"),
        ("rounding-1", "and n % 2", "and (n + 1) % 2", "rounded scores"),
    ],
}

NATIVE = [
    ("scalar", "engine.c", "sum += 2 * dot * dot", "sum += dot * dot", "scalar"),
    ("scalar", "engine.c", "dual == bound", "dual != bound", "scalar"),
    ("scalar", "engine.c", "corr > a->tau[l]", "corr >= a->tau[l]", "scalar"),
    ("avx2", "vector.inc", "twice_d = SET(2 * d)", "twice_d = SET((WIDTH == 4 ? 1 : 2) * d)",
     "Gram path mismatch"),
    ("avx512f", "vector.inc", "tau = LOAD(a->tau + l)",
     "tau = SUB(LOAD(a->tau + l), SET(WIDTH == 8))", "encoder path mismatch"),
]


def mutate(source, old, new):
    if source.count(old) != 1 or old == new:
        raise RuntimeError(f"ambiguous or missing mutation site {old!r}")
    return source.replace(old, new)


def python_mutants(tmp):
    killed = 0
    for module, cases in PYTHON.items():
        path = ROOT / (module + ".py")
        source = path.read_text(encoding="utf-8")
        verify = runpy.run_path(str(path))["verify"]
        with (ROOT / "data" / (module + ".jsonl")).open(encoding="utf-8") as data:
            rows = {row["name"]: row for row in map(json.loads, data)}
        for name, old, new, diagnostic in cases:
            verify(rows[name])
            target = tmp / path.name
            target.write_text(mutate(source, old, new), encoding="utf-8")
            check = runpy.run_path(str(target))["verify"]
            try:
                check(rows[name])
            except ValueError as exc:
                if str(exc) != diagnostic:
                    raise
                killed += 1
            else:
                raise RuntimeError(f"survived {module} mutation {old!r} on {name}")
    return killed


def native_mutants(tmp):
    sources = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "native").iterdir()
               if p.suffix in {".c", ".h", ".inc"}}
    cc = shlex.split(os.environ.get("CC", "cc"))
    flags = ["-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpedantic"]
    units = sorted(name for name in sources if name.endswith(".c"))

    def run(files):
        for name, source in files.items():
            (tmp / name).write_text(source, encoding="utf-8")
        subprocess.run([*cc, *flags, *units, "-o", "test"], cwd=tmp, check=True)
        return subprocess.run([tmp / "test"], cwd=tmp, capture_output=True, text=True)

    baseline = run(sources)
    baseline.check_returncode()
    paths = baseline.stdout.split(" paths=")[1].split()[0].split(",")
    if paths[0] != "scalar" or "differing_bits=0" not in baseline.stdout:
        raise RuntimeError("unexpected native baseline")
    killed = 0
    for path, name, old, new, diagnostic in NATIVE:
        if path in paths:
            result = run({**sources, name: mutate(sources[name], old, new)})
            if result.returncode != 1 or result.stderr.strip() != "verification failure: " + diagnostic:
                raise RuntimeError(f"unexpected {path} mutation result for {old!r}: {result}")
            killed += 1
    return killed


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        work = Path(directory)
        py = python_mutants(work)
        native = native_mutants(work)
        print(f"source mutants killed python={py} native={native} unsupported={len(NATIVE)-native}")
