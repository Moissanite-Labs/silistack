"""Adversarial tests. Count only the expected behavior change as a kill."""

import ast
from fractions import Fraction as F
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

PY = [sys.executable, "-I", "-O", "-B", "-W", "error", "python/verify.py"]
SAN = ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O0",
       "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
       "-fno-sanitize-recover=all", "-no-pie"]


def run(cmd, reason=None):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if reason is None:
        ok = result.returncode == 0 and not result.stderr
    else:
        ok = (result.returncode == 1 and not result.stdout
              and "verification failed: " + reason in result.stderr
              and result.stderr.count("\n") == 1)
    if not ok:
        raise ValueError(f"unexpected result for {cmd} expected {reason!r} got {result}")


def static_checks():
    for source in Path("python").glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Assert):
                raise ValueError(f"assertion in {source}")
            if source.name == "drift.py":
                continue
            if ((isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)))
                    or (isinstance(node, ast.Name) and node.id in ("float", "complex"))):
                raise ValueError(f"inexact scalar in {source}")
    for source in Path("c").glob("*.[ch]"):
        if re.search(r"\b(float|double|assert)\b", source.read_text()):
            raise ValueError(f"unexpected numeric type or assertion in {source}")


def records(tmp):
    corpus = Path("data/certificates.txt").read_bytes()
    lines = corpus.splitlines(keepends=True)
    bad = [
        b"", corpus[1:], corpus.replace(b" 1\n", b" 2\n", 1),
        corpus.replace(b"\n", b"\r\n", 1), lines[0] + b"X" * 4096,
        corpus.replace(b"HIPPO", b"HIP\0O", 1),
        corpus.replace(b"HIPPO 2", b"HIPPO 02", 1),
        corpus.replace(b"HIPPO 2", b"HIPPO 4", 1),
        corpus.replace(b"2/5", b"4/10", 1),
        corpus.replace(b"2/5", b"2/0", 1),
        corpus.replace(b"2/5 0", b"2/5 1", 1),
        b"".join(lines[:1] + lines[2:]),
        b"".join(lines[:2] + lines[1:]),
        b"".join(lines[:1] + lines[2:3] + lines[1:2] + lines[3:]),
        corpus[:-1], corpus + b"\0",
    ]
    for family in (b"HIPPO", b"TUSTIN", b"EULER", b"LTI", b"AFFINE", b"SSD", b"KERNEL"):
        line = next(row for row in lines if row.startswith(family + b" "))
        prefix, witness, residual = line.rsplit(b" ", 2)
        num, den = witness.split(b"/")
        changed = f"{int(num) + 1}".encode() + b"/" + den
        bad.append(corpus.replace(line, b" ".join((prefix, changed, residual)), 1))
    if corpus in bad or len(set(bad)) != len(bad):
        raise ValueError("duplicate or ineffective record mutation")
    path = tmp / "changed.txt"
    for variant in bad:
        path.write_bytes(variant)
        reason = "trailing certificate data" if variant.startswith(corpus) else "certificate mismatch"
        for command in (PY, ["build/verify"], ["build/sanitize"]):
            run([*command, path], reason)
    print(f"records  {len(bad)}/{len(bad)} killed by each of 3 replays", flush=True)


def change(source, old, new):
    if old == new or source.count(old) != 1:
        raise ValueError(f"mutation site is missing or ambiguous: {old}")
    return source.replace(old, new)


def load_module(name, edit=()):
    path = Path("python") / f"{name}.py"
    code = path.read_text()
    if edit:
        code = change(code, *edit)
    module = ModuleType(name)
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


def py_reject(probe, module, reason):
    try:
        probe(module)
    except ValueError as exc:
        if str(exc) != reason:
            raise
    else:
        raise ValueError(f"expected rejection for {reason}")


def python_boundary():
    scan = load_module("scan")
    cases = [
        ("scan", lambda m: m.check_affine([], [0], [[1]]), "empty affine problem"),
        ("scan", lambda m: m.check_affine([(1, [0])], [0], [[0]]), "invalid partition"),
        ("scan", lambda m: m.check_affine([(1, [0])], [0], [[2]]), "invalid partition"),
        ("scan", lambda m: m.check_affine([(1, [0])], [0,1], [[1]]), "wrong vector length"),
        ("scan", lambda m: m.check_affine([("1", [0])], [0], [[1]]), "expected an exact scalar"),
        ("scan", lambda m: m.ssd(8, 3, 17), "invalid SSD shape"),
        ("scan", lambda m: m.check_ssd([0], [[1]], [[1]], [1], 1), "decay outside (0,1)"),
        ("scan", lambda m: m.check_ssd([1], [[1]], [[1]], [1], 1), "decay outside (0,1)"),
        ("scan", lambda m: m.check_ssd([F(1,2)], [[1]], [[1]], [1], 1, [([[0]], [[0]])]),
         "invalid basis inverse"),
        ("stability", lambda m: m.hippo(9), "unsupported LegS order"),
        ("stability", lambda m: m.tustin(4, 0, 1), "nonpositive Tustin step"),
        ("stability", lambda m: m.euler(6, 65), "Euler witness domain"),
        ("stability", lambda m: m.lti(64, 3), "LTI witness domain"),
        ("kernel", lambda m: m.kernel(256, 63, 17), "kernel shape"),
        ("kernel", lambda m: m.kernel(255, 64, 17), "kernel shape"),
    ]
    for module, probe, error in cases:
        py_reject(probe, load_module(module), error)
    # Exercise arbitrary dimensions, non-power-of-two lengths, and every
    # partition of seven events. Each of six gaps can include a cut.
    partitions = []
    for mask in range(64):
        ends = [0] + [i+1 for i in range(6) if mask & (1 << i)] + [7]
        partitions.append([b-a for a, b in zip(ends, ends[1:])])
    for n in (1, 3, 5):
        v = list(range(1, n+1))
        a = [[F(i - 2*j, 3) for j in v] for i in v]
        scan.check_affine([(a, v), (a[::-1], v[::-1])] * 3 + [(a, v)], v, partitions)
        scan.check_ssd([F(2,3)] * 9, [v] * 9, [v[::-1]] * 9, list(range(9)), 3)
    print(f"Python boundaries  {len(cases)} rejected, 192 partitions and 3 SSD cases passed")


def python_mutants():
    affine = lambda m: m.affine(8, 1, 3, 17)
    ssd = lambda m: m.ssd(8, 2, 17)
    tustin = lambda m: m.tustin(8, 10, 1)
    kernel = lambda m: m.kernel(256, 64, 17)
    edits = [
        ("scan", "_compose(_compose(c, b), a)", "_compose(_compose(b, c), a)",
         affine, "affine associativity"),
        ("scan", "_compose(layer[t], layer[t - stride])", "_compose(layer[t - stride], layer[t])",
         affine, "tree recurrence mismatch"),
        ("scan", "_compose(prefix, carry)", "_compose(carry, prefix)",
         affine, "chunk composition mismatch"),
        ("scan", "intra[t] + product *", "intra[t] - product *",
         ssd, "SSD boundary mismatch"),
        ("scan", "_mv(tuple(zip(*inverse, strict=True)), v)", "_mv(change, v)",
         ssd, "basis changed the causal map"),
        ("stability", "if residual <= 0:", "if residual < 0:",
         tustin, "LDL accepted a zero pivot"),
        ("stability", "abs(x) >= 1 for x in eigenvalues", "abs(x) < 1 for x in eigenvalues",
         tustin, "Tustin Schur condition"),
        ("stability", "or abs(lam) <= 1:", "or abs(lam) >= 1:",
         lambda m: m.euler(6, 64), "Euler instability condition"),
        ("stability", "taps.append(_dot(row, b))", "taps.append(-_dot(row, b))",
         lambda m: m.lti(8, 2), "LTI convolution versus recurrence"),
        ("kernel", "if local + carry != h << p:", "if local - carry != h << p:",
         kernel, "integer chunk state"),
        ("kernel", "sign * (sum(columns) + projection)", "sign * (sum(columns) - projection)",
         kernel, "integer chunk projection"),
    ]
    for name, old, new, probe, error in edits:
        probe(load_module(name))
        py_reject(probe, load_module(name, (old, new)), error)
    # A weakened gate predicate must accept the counterexample rejected above.
    mutant = load_module("scan", ("not 0 < a < 1", "not 0 < a <= 1"))
    if mutant.check_ssd([1], [[1]], [[1]], [1], 1) != (1,):
        raise ValueError("unexpected gate mutant result")
    print(f"Python source  {len(edits)+1}/{len(edits)+1} killed", flush=True)


def c_mutants(tmp):
    exe = tmp / "probe"
    compile_cmd = [*SAN, "-I", tmp, "-I", "c", "tests/boundary.c", "-o", exe]
    run(compile_cmd)
    run([exe, "ok"])
    negatives = {
        "zero": "zero denominator", "division": "division by zero", "minimum": "signed range",
        "sum": "addition overflow", "product": "multiplication overflow",
        "denominator": "multiplication overflow", "shift": "kernel shift range",
        "lossy": "inexact dyadic shift", "state": "kernel state bound", "shape": "kernel shape",
        "map": "kernel map exponent", "junction": "kernel affine junction",
        "order": "LegS order", "step": "Tustin step", "euler": "Euler domain",
        "lti": "LTI input", "affine": "block", "chunk": "SSD chunk width", "seed": "SSD seed",
    }
    for key, error in negatives.items():
        run([exe, key], error)
    print(f"C boundaries  {len(negatives)} rejected, positive suite passed", flush=True)

    # Each temporary header shadows just that file in the original include tree.
    # For the last two mutants the *invalid* input becomes accepted.
    edits = [
        ("scan", "scan_compose(scan_compose(e, mid), first)",
         "scan_compose(scan_compose(mid, e), first)", "ok", "affine associativity"),
        ("scan", "scan_compose(nodes[r], nodes[r - step])",
         "scan_compose(nodes[r - step], nodes[r])", "ok", "tree recurrence mismatch"),
        ("scan", "scan_compose(local[j], blocks[owner[j]])",
         "scan_compose(blocks[owner[j]], local[j])", "ok", "chunk composition mismatch"),
        ("scan", "add(intra[t], carry)", "sub(intra[t], carry)", "ok", "SSD boundary mismatch"),
        ("scan", "scan_mv(inv_t, input[t].c)", "scan_mv(s, input[t].c)", "ok", "basis map mismatch"),
        ("stability", "if (pivot.n <= 0)", "if (pivot.n < 0)", "ok", "LDL accepted a zero pivot"),
        ("stability", "magnitude(pole.n) < pole.d", "magnitude(pole.n) > pole.d", "ok",
         "Tustin Schur condition"),
        ("stability", "magnitude(pole.n) > pole.d", "magnitude(pole.n) < pole.d", "ok",
         "Euler instability"),
        ("stability", "taps[k] = st_output(x, y);", "taps[k] = neg(st_output(x, y));", "ok",
         "LTI convolution versus recurrence"),
        ("kernel", "x[5] += x[3];", "x[5] += x[1];", "ok", "kernel prefix mismatch"),
        ("kernel", "carry[d] = q ? kernel_from_zero(prefix[(q - 1) * k.dim + d]) : 0;",
         "carry[d] = 0;", "ok", "kernel SSD projection mismatch"),
        ("kernel", "value % divisor != 0", "value % divisor < 0", "lossy", None),
        ("kernel", "x < -2048 || x > 2048", "x < -2048 || x > 2049", "state", None),
    ]
    if subprocess.check_output(["build/verify", "--features"]).strip() == b"avx512f":
        edits.append(("kernel", "x[5] = _mm512_add_epi32(x[5], x[3]);",
                      "x[5] = _mm512_add_epi32(x[5], x[1]);", "ok", "kernel prefix mismatch"))
    for name, old, new, probe, error in edits:
        header = tmp / f"{name}.h"
        header.write_text(change((Path("c") / header.name).read_text(), old, new))
        run(compile_cmd)
        header.unlink()
        run([exe, probe], error)
    print(f"C source  {len(edits)}/{len(edits)} killed", flush=True)


def main():
    static_checks()
    python_boundary()
    python_mutants()
    with TemporaryDirectory(dir="build/tmp") as directory:
        tmp = Path(directory)
        c_mutants(tmp)
        records(tmp)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"audit child peak RSS {rss} KiB  no sanitizer diagnostics")
    if rss >= 250 * 1024:
        raise ValueError("audit exceeds RSS budget")


if __name__ == "__main__":
    main()
