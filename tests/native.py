"""Compile one fault at a time. Require a clean build and a semantic rejection."""

import re
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Only one kernel changes per executable. Both vector builds still link
# to the original scalar tail.
TARGETS = {"scalar": ("1", []), "avx2": ("8", ["-mavx2"]),
           "avx512": ("16", ["-mavx512f"])}
FAULTS = {
    "scalar": [
        ("square(sub(n, r))", "square(n)"),
        ("mul(mul(a, b), distance)", "mul(add(a, b), distance)"),
        ("mul(add(a, b), p)", "mul(add(a, b), q)"),
        ("constant(4095)", "constant(4096)"),
        ("CHECK(41, add(p, q))", "CHECK(41, add(combined, q))"),
    ],
    "avx2": [
        ("mul(m.num, l.den)", "mul(m.num, m.den)"),
        ("moment(b, u, a1, x, c1, h)", "moment(b, u, a1, y, c1, h)"),
        ("mul(a, distance)", "mul(b, distance)"),
        ("quotient(s, z)", "quotient(z, s)"),
        ("match_scalar(data, stride, i, end)", "match_scalar(data, stride, end, end)"),
    ],
    "avx512": [
        ("mul(b, left), mul(a, right)", "mul(a, right), mul(b, left)"),
        ("add(d, add(a3, c3))", "add(d, add(a3, c1))"),
        ("moment(ap, x, bp, x, cq, h)", "moment(ap, x, bp, x, cq, k)"),
        ("product(xx, yy)", "sum(xx, yy)"),
        ("score_scalar(data, stride, i, end)", "score_scalar(data, stride, end, end)"),
    ],
    "precision": [
        ("(q & 1u)", "!(q & 1u)"),
        ("w[10] < w[11]", "w[10] > w[11]"),
        ("n / a &&", "n / a + 1 &&"),
    ],
    "cascade": [
        ("a.num * b.den > b.num * a.den", "a.num * b.den >= b.num * a.den"),
        ("to->x += from.x;", "to->x += from.y;"),
        ("expect(stream, (n - r) * (n - r))", "expect(stream, n * (n - r))"),
    ],
}
ENGINES = {"scalar": "scalar", "avx2": "AVX2", "avx512": "AVX-512F"}


def test(build, cc, flags, work):
    root = Path("build") / build
    objects = {name: root / (name + ".o") for name in ("main", *FAULTS)}
    baseline = subprocess.run([root / "verify"], capture_output=True, text=True, check=True)
    if baseline.stderr or baseline.stdout.count("differing_bits=0") != 3:
        raise RuntimeError("baseline did not pass cleanly")
    killed = 0
    for unit, faults in FAULTS.items():
        name = "kernel" if unit in TARGETS else unit
        source = Path(f"native/{name}.c").read_text(encoding="utf-8")
        options = []
        if unit in TARGETS:
            width, isa = TARGETS[unit]
            options = [f"-DWIDTH={width}", *isa]
        for old, new in faults:
            if source.count(old) != 1:
                raise RuntimeError(f"ambiguous mutation: {old}")
            changed = work / "mutant.c"
            changed.write_text(source.replace(old, new), encoding="utf-8")
            obj, exe = work / "changed.o", work / "verify"
            subprocess.run([*cc, *flags, *options, "-Inative", "-c", changed, "-o", obj],
                           check=True)
            link = [obj if k == unit else path for k, path in objects.items()]
            subprocess.run([*cc, *flags, *link, "-o", exe], check=True)
            result = subprocess.run([exe], capture_output=True, text=True, timeout=15)
            pattern = "invalid corpus"
            if unit in TARGETS:
                pattern = ENGINES[unit] + (r" tail mismatch" if "_scalar(" in old else
                                            r" mismatch: match=[0-9a-f]{8} score=[0-9a-f]{8}")
            if result.returncode != 1 or not re.fullmatch(pattern + "\n", result.stderr):
                raise RuntimeError(f"{build} {unit} {new}: exit={result.returncode} {result.stderr}")
            killed += 1
    print(f"Native source ({build}) {killed}/{sum(map(len, FAULTS.values()))} killed")


if __name__ == "__main__":
    compiler, strict, opt, san = map(shlex.split, sys.argv[1:])
    with TemporaryDirectory(dir="build") as directory:
        test("opt", compiler, strict + opt, Path(directory))
        test("san", compiler, strict + san, Path(directory))
