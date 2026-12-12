"""Black-box record and source mutation tests. Never edit the working sources."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import resource
import shlex
import subprocess
import sys


CORPUS = Path("data/certificates.txt").read_bytes()
PY = [sys.executable, "-I", "-O", "-B", "-W", "error"]
CHECKERS = [PY + ["python/verify.py"], ["build/verify"], ["build/verify-san"]]
CC = shlex.split(os.environ.get("CC", "gcc")) + [
    "-std=c11", "-Wall", "-Wextra", "-Werror", "-O1", "-g", "-Ic",
    "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all", "-no-pie",
]


def cases():
    lines = CORPUS.decode("ascii").splitlines()

    def line(i, replacement):
        copy = lines.copy()
        copy[i - 1] = replacement
        return ("\n".join(copy) + "\n").encode("ascii")

    def change(i, *edits):
        fields = lines[i - 1].split()
        for j, word in edits:
            fields[j] = str(word)
        return line(i, " ".join(fields))

    def retag(i, j):
        return line(i, lines[i-1].split()[0] + " " + lines[j-1].split(" ", 1)[1])

    top = 2**63 - 1
    # At the last LDL pivot the sum of three negative squares overflows.
    overflow = [top if (i == 3) != (j == 3) else int(i == j)
                for i in range(4) for j in range(4)]
    bad = {
        "empty": b"",
        "truncated": CORPUS[:-1],
        "extra_record": CORPUS + CORPUS.splitlines(keepends=True)[0],
        "extra_field": line(1, lines[0] + " 0"),
        "no_loss": line(1, lines[0][:-2]),
        "bad_tag": change(1, (0, "OBSX")),
        "oversize_line": line(1, "X" * 8192),
        "oversize_file": b"X" * (36 * 8192 + 1),
        "crlf": CORPUS.replace(b"\n", b"\r\n", 1),
        "nonascii": b"\xff" + CORPUS[1:],
        "nul": CORPUS.replace(b" ", b"\0", 1),
        "space": CORPUS.replace(b" ", b"  ", 1),
        "tab": CORPUS.replace(b" ", b"\t", 1),
        "zero_dimension": change(1, (1, 0)),
        "dimension": change(1, (1, 9)),
        "fractional_dimension": change(1, (1, "1/2")),
        "mask_bits": change(1, (2, 2)),
        "negative_mask": change(1, (2, -1)),
        "addition_overflow": line(1, "OBS 4 0 " + " ".join(map(str, overflow + [0]*13))),
        "multiplication_overflow": line(2, f"OBS 1 1 {top} {top} {top} -{top} {top} 0"),
        "negative_definite": line(2, "OBS 1 1 -2 -3 -2 3 -2 -9"),
        "singular": line(1, "OBS 1 0 0 1 0 0 0"),
        "asymmetric": change(3, (4, 2)),
        "pivot": change(3, (10, 2)),
        "schur": change(2, (-2, 3)),
        "off_diagonal_schur": change(4, (-3, 1)),
        "energy": change(2, (-1, 10)),
        "kkt": change(3, (11, "-1/3")),
        "zeroing": change(3, (12, 0)),
        "magnitude_margin": change(13, (3, 100), (23, 100)),
        "loss_6": change(26, (30, 19)),
        "tie_break": change(14, (-4, 5)),
        "wrong_optimum": change(26, (-4, 5)),
        "first": change(26, (-3, 1)),
        "repeat": change(26, (-2, 0)),
        "greedy_cost": change(26, (-1, 16)),
        "greedy_optimal": retag(26, 18),
        "magnitude_optimal": retag(26, 14),
        "well_conditioned": retag(27, 14),
        "block_loss": change(28, (81, 0)),
        "block_optimum": change(29, (-2, 51)),
        "block_cost": change(29, (-1, 0)),
        "gram": change(30, (9, 0)),
        "null_zero": change(30, (25, 0), (26, 0), (27, 0)),
        "null_residual": change(30, (25, -1)),
        "no_ridge": change(30, (29, 0)),
        "ridge_tie": change(30, (29, 2)),
        "ridge_reverse": change(30, (29, 4)),
        "ridge_pivot": change(30, (34, 7)),
        "ridge_inverse": change(30, (39, 3)),
        "row_bound": change(33, (1, 5)),
        "bad_width": change(33, (2, 6)),
        "input_width": change(33, (10, 32768)),
        "dense_mismatch": change(33, (3, 1)),
        "stored_zero": change(33, (8, 0)),
        "value_width": change(33, (9, -32769)),
        "metadata_width": change(33, (7, 256)),
        "same_index": change(33, (7, 5)),
        "index_order": change(33, (7, 1)),
        "padding": change(33, (7, 20)),
        "wrong_support": change(33, (7, 8)),
        "output": change(33, (-1, 1099594988)),
        "last_output": change(36, (-1, 0)),
    }
    for token in ("+1", "01", "-0", "1/1", "3/0", "6/10", "3/-5", "3/05",
                  "3.0", "1e0", "1_0", "0/7", str(top + 1), f"1/{top + 1}"):
        # The free weight on this empty mask can take any rational value.
        # Rejection must therefore come from the parser.
        bad["number_" + token] = change(1, (4, token))
    if CORPUS in bad.values() or len(set(bad.values())) != len(bad):
        raise ValueError("identical mutants")
    return bad


def run(cmd, name, diagnostic=None, expected=None):
    p = subprocess.run(cmd, capture_output=True)
    if diagnostic is None:
        ok = p.returncode == 0 and not p.stderr and (expected is None or p.stdout == expected)
    else:
        ok = (p.returncode == 1 and diagnostic.encode() in p.stderr
              and len(p.stderr.splitlines()) == 1 and not p.stdout
              and b"Sanitizer" not in p.stderr and b"runtime error" not in p.stderr)
    if not ok:
        raise ValueError(f"{name} failed on {cmd}, rc={p.returncode}, "
                         f"out={p.stdout[:300]!r}, err={p.stderr[:600]!r}")
    return p.stdout


def accepted(cmd, path, data, name):
    path.write_bytes(data)
    run(cmd + [path], name, expected=sha256(data).hexdigest().encode() + b"\n")


def record_tests(path, bad):
    for cmd in CHECKERS:
        accepted(cmd, path, CORPUS, "baseline")
    for name, data in bad.items():
        path.write_bytes(data)
        for cmd in CHECKERS:
            reason = ""
            if name == "kkt":
                reason = "KKT gradient"
            if name == "negative_definite":
                reason = "nonpositive LDL pivot"
            if name.endswith("_overflow") and cmd != CHECKERS[0]:
                reason = name.replace("_", " ")
            run(cmd + [path], name, diagnostic=reason)
    print(f"record_mutants={len(bad)}/{len(bad)} clean_rejections={len(bad)*len(CHECKERS)}")


# Each weakened guard must admit its specific invalid input and still accept
# the valid corpus. Mutants of internal identities must fail at that identity.
# A build failure, crash, generic exception or sanitizer error never counts.
PY_EDITS = [
    ("pivot > 0", "pivot != 0", "negative_definite"),
    ("s == claimed_s", "len(s) == len(claimed_s)", "schur"),
    ("loss == claimed_loss", "loss <= claimed_loss", "energy"),
    ("100 * loss", "10 * loss", "magnitude_margin"),
    ("require(mask(best) == f.integer()", "require(mask(best) <= f.integer()", "tie_break"),
    ("min(total, losses[magnitude]) >", "min(total, losses[magnitude]) >=", "greedy_optimal"),
    ("total == f.number()", "total <= f.number()", "greedy_cost"),
    ("any(v) and not any", "not any", "null_zero"),
    ("dot(row, x) == f.integer()", "dot(row, x) <= f.integer()", "output"),
    ("gradient[i] == 0", "gradient[i] != 0", "!KKT gradient"),
    ("g == inverse(submatrix(h, active, active))", "g != inverse(submatrix(h, active, active))",
     "!inverse downdate"),
    ("(b - a) * z", "(a - b) * z", "!resolvent identity"),
    ("i < j, \"index order\"", "i > j, \"index order\"", "!index order"),
]

C_EDITS = [
    ("exact.h", "x.n > 0", "x.n != 0", "negative_definite"),
    ("verify.c", "equal(s, result.schur)", "s.rows == result.schur.rows", "schur"),
    ("verify.c", "eq(claimed, result.cost)", "sub(claimed, result.cost).n >= 0", "energy"),
    ("verify.c", "(Q){100, 1}", "(Q){10, 1}", "magnitude_margin"),
    ("verify.c", "integer(0, 15) == pairs[best]", "integer(0, 15) >= pairs[best]", "tie_break"),
    ("verify.c", "sub(greedy.spent, costs[best]).n > 0",
     "sub(greedy.spent, costs[best]).n >= 0", "greedy_optimal"),
    ("verify.c", "eq(read_q(), greedy.spent)", "sub(read_q(), greedy.spent).n >= 0", "greedy_cost"),
    ("verify.c", "!equal(v, zeros(4, 1)) && ", "", "null_zero"),
    ("verify.c", "equal(select_block(gradient, k, 1)", "!equal(select_block(gradient, k, 1)",
     "!KKT gradient"),
    ("verify.c", "equal(select_block(state->g, active, active), fresh)",
     "!equal(select_block(state->g, active, active), fresh)", "!inverse downdate"),
    ("verify.c", "scale(sub(b, a), product(ga, gb))",
     "scale(sub(a, b), product(ga, gb))", "!resolvent identity"),
]

KERNEL_EDITS = [
    ("i0 >= i1", "i0 > i1"),
    ("if (count != 2)", "if (count > 2)"),
    ("(meta[k/8] >> 4) != 0", "(meta[k/8] >> 4) > 1"),
]


def edit(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected a unique mutation site for {old!r}")
    return source.replace(old, new)


def exercise(cmd, test, bad, target):
    if target.startswith("!"):
        test.write_bytes(CORPUS)
        run(cmd + [test], target, diagnostic=target[1:])
    else:
        accepted(cmd, test, CORPUS, "positive control")
        accepted(cmd, test, bad[target], target)


def source_tests(folder, test, bad):
    script = folder / "verify.py"
    source = Path("python/verify.py").read_text()
    for old, new, target in PY_EDITS:
        script.write_text(edit(source, old, new))
        exercise(PY + [script], test, bad, target)
    print(f"python_source_mutants={len(PY_EDITS)}/{len(PY_EDITS)}")
    exe = folder / "mutant"
    for filename, old, new, target in C_EDITS:
        for file in ("verify.c", "exact.h"):
            source = (Path("c") / file).read_text()
            (folder / file).write_text(edit(source, old, new) if file == filename else source)
        run(CC + [folder / "verify.c", "build/spmv-san.o", "-o", exe], target)
        exercise([exe], test, bad, target)
    print(f"c_verifier_source_mutants={len(C_EDITS)}/{len(C_EDITS)}")

    info = run(["build/bench-san", "--check"], "kernel baseline")
    edits = [(old, new, b"format boundary check failed") for old, new in KERNEL_EDITS]
    if b"kernels=4" in info:
        edits.append(("_mm512_set1_epi32(3)", "_mm512_set1_epi32(2)", b"sparse_avx512f failed"))
    else:
        print("AVX-512F unavailable, SIMD-specific source mutant skipped")
    for old, new, message in edits:
        file = folder / "spmv.c"
        file.write_text(edit(Path("c/spmv.c").read_text(), old, new))
        run(CC + [file, "build/bench-san.o", "-o", exe], old)
        p = subprocess.run([exe, "--check"], capture_output=True)
        if (p.returncode != 1 or not p.stderr.startswith(message)
                or len(p.stderr.splitlines()) != 1):
            raise ValueError(f"kernel mutation {old!r}, status={p.returncode}, {p.stderr!r}")
    print(f"c_kernel_source_mutants={len(edits)}/{len(edits)}")
    return len(PY_EDITS) + len(C_EDITS) + len(edits)


def main():
    bad = cases()
    with TemporaryDirectory(dir="build") as tmp:
        path = Path(tmp) / "test.txt"
        record_tests(path, bad)
        total = len(bad) + source_tests(Path(tmp), path, bad)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"killed={total}/{total} survivors=0 sanitizer_errors=0 audit_peak_child_rss_KiB={peak}")
    if peak >= 250 * 1024:
        raise ValueError("RSS limit exceeded")


if __name__ == "__main__":
    main()
