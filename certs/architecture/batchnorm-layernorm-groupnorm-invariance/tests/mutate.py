"""Change one value or expression at a time. Count only explicit rejections."""

import subprocess
import sys
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".build"
ARCHIVE = run_path(str(ROOT / "proofs/archive.py"))

GENERATORS = {
    "geometry": (
        ("t / root for t in residual", "-t / root for t in residual"),
        ("_groups(affine, 2)", "_groups(affine, 4)"),
        ("shifted = [t + _B for t in x]", "shifted = x[:]"),
    ),
    "batch": (
        ("(x - mean) / sigma", "(mean - x) / sigma"),
        ('"expected_biased": biased,', '"expected_biased": biased * F(size, size - 1),'),
        ("_normalise(_CURRENT, mean, variance)", 'train["outputs"]'),
    ),
    "cancellation": (
        ("2 * remainder > step", "2 * remainder >= step"),
        ("m2 += delta * (x - mean)", "m2 += delta * delta"),
        ("n ** 3", "n ** 2"),
    ),
}


def change(source, old, new):
    if source.count(old) != 1 or old == new:
        raise ValueError(f"ambiguous mutation {old}")
    return source.replace(old, new)


def require_rejection(verify, data, name):
    try:
        verify(data)
    except ValueError:
        return
    raise ValueError(f"surviving mutation {name}")


def perturb(verify, data, container):
    count = 0
    for key in (range(len(container)) if type(container) is list else container):
        original = container[key]
        if type(original) in (list, dict):
            count += perturb(verify, data, original)
        else:
            container[key] = original + 1
            require_rejection(verify, data, key)
            container[key] = original
            count += 1
    return count


def python_mutations(directory):
    leaves = sources = 0
    target = directory / "generator.py"
    for name, domain in ARCHIVE["modules"]():
        verify = domain["verify"]
        source = (ROOT / "proofs" / f"{name}.py").read_text(encoding="utf-8")
        data = ARCHIVE["decode"]((ROOT / "certificates" / f"{name}.json").read_bytes())
        verify(data)
        leaves += perturb(verify, data, data)
        verify(data)
        for old, new in GENERATORS[name]:
            target.write_text(change(source, old, new), encoding="utf-8")
            mutant = run_path(str(target))["generate"]()
            require_rejection(verify, mutant, old)
            sources += 1
    print(f"Python mutations killed={leaves + sources}/{leaves + sources} "
          f"({leaves} values, {sources} source edits)", flush=True)


FLAGS = {
    "scalar": ["-DLANES=1", "-mno-avx"],
    "avx2": ["-DLANES=8", "-mavx2"],
    "avx512f": ["-DLANES=16", "-mavx512f"],
    "tensor": [],
}
SCALAR = (
    ("sum += x[i];", "sum -= x[i];"),
    ("* (count - 1);", "* count;"),
    ("a->corrected > 0", "a->corrected >= 0"),
    ("a->energy > 0", "a->corrected > 0"),
    ("gain * x[i] != y[i]", "gain * x[i] != y[i] && i >= 2"),
    ("+ (int64_t)n * shift", "- (int64_t)n * shift"),
)
VECTOR = (
    ("gain * x[i] != y[i]", "gain * x[i] != y[i] && i < LANES"),
    ("V(mul_epi32)(odd, odd)", "V(mul_epi32)(a, odd)"),
    ("V(sub_epi32)(nx,", "V(add_epi32)(nx,"),
    ("i += LANES) {\n        if (unequal", "i += LANES) {\n        if (i && unequal"),
    ("sum += x[i];", "sum -= x[i];"),
)
PARTITIONS = (
    ("s.channels + index", "s.channels + (index + 1) % s.channels"),
    ("family == GROUP ? s.groups : 1", "1"),
)


def native_mutations(directory, compiler):
    # Each mutant replaces one object in the very same test executable.
    subprocess.run([BUILD / "verify"], check=True, stdout=subprocess.DEVNULL)
    binary = directory / "verify"
    objects = [*FLAGS, "check", "bench"]
    count = 0
    for path, edits in (("scalar", SCALAR), ("avx2", VECTOR),
                        ("avx512f", VECTOR), ("tensor", PARTITIONS)):
        unit = "tensor.c" if path == "tensor" else "kernel.c"
        source = (ROOT / "native" / unit).read_text(encoding="utf-8")
        other = [BUILD / f"{obj}.o" for obj in objects if obj != path]
        for old, new in edits:
            mutant = directory / unit
            mutant.write_text(change(source, old, new), encoding="utf-8")
            subprocess.run([*compiler, "-I", ROOT / "native", *FLAGS[path],
                            f"-DIMPLEMENTATION={path}", mutant, *other, "-o", binary],
                           check=True)
            run = subprocess.run([binary], capture_output=True, text=True)
            if run.returncode != 1 or not run.stderr.startswith("verification failed at tensor"):
                raise ValueError(f"{path}: no explicit rejection of {old}: {run.stderr}")
            count += 1
    print(f"Native source mutations killed={count}/{count}")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        python_mutations(Path(temp))
        if sys.argv[1:]:
            native_mutations(Path(temp), sys.argv[1:])
