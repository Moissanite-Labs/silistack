"""Fault injection against full verifiers. A crash or compiler error is a test failure."""

from hashlib import sha256
import os
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from support import BUILD, CORPUS, PY, check, report_peak, run

VERIFIERS = ([*PY, "-O", "-W", "error", "python/certify.py"],
             [BUILD / "verify"], [BUILD / "san/verify"])


def corruptions(data):
    # Each row key is unique. Vary content as well as the canonical encoding.
    edits = [
        ("version", "HIC 1", 1, "2"),
        ("leading-zero", "MATRIX 2 ", 1, "02"),
        ("huge-count", "MATRIX 4 ", 2, "9" * 4096),
        ("Sylvester-sign", "ROW 8 3 ", 3, "--------"),
        ("Paley-12", "ROW 12 1 ", 3, "+++-+++---+-"),
        ("Paley-28", "ROW 28 7 ", 3, "+" * 28),
        ("signed-pair", "PAIR 64 19 ", 5, "123456"),
        ("obstruction", "SPIKE 256 ", -1, "1"),
        ("tensor", "TENSOR 12 128 ", 3, "1536"),
        ("cube", "CUBE 16 ", 2, "65535"),
        ("kurtosis", "MEAN 16 flat ", 5, "3/1"),
        ("unreduced", "MEAN 4 flat ", 5, "10/4"),
        ("zero-denominator", "PRODUCT 256 2 ", 6, "1/0"),
        ("seed", "PRODUCT 256 4 ", 3, "3512"),
        ("quant-scale", "QUANT 0 2 ", 5, "10601/8"),
        ("dot-error", "QUANT 15 4 ", -1, "0/1"),
        ("kernel-word", "KERNEL 1536 42 ", 256, "2147483648"),
        ("last-lane", "KERNEL 8192 2026 ", -1, "-1"),
    ]
    lines = data.decode("ascii").splitlines()
    for name, prefix, col, value in edits:
        index, = (i for i, line in enumerate(lines) if line.startswith(prefix))
        fields = lines[index].split()
        fields[col] = value
        mutated = lines.copy()
        mutated[index] = " ".join(fields)
        yield name, ("\n".join(mutated) + "\n").encode()
    yield "truncated", data[:-1]
    yield "foreign-bytes", data.replace(b"HIC ", b"HIC \xff", 1)
    yield "CRLF", data.replace(b"\n", b"\r\n", 1)
    yield "duplicate", data.replace(b"HIC 1\n", b"HIC 1\nHIC 1\n", 1)
    yield "appended", data + b"\x00"
    yield "empty", b""


# (unit, original text, mutated text, expected diagnostic)
PYTHON = [
    ("algebra", "u + w, u - w", "u + w, u + w", "butterfly columns"),
    ("algebra", "if field_sum(i, j, q) in residues",
     "if (field_sum(i, j, q) in residues) ^ (q == 11 and i == j == 0)", "Gram"),
    ("algebra", "and 0 not in residues", "and 0 in residues", "field squares"),
    ("algebra", "n * max(map(abs, x)) ** 2", "max(map(abs, x)) ** 2", "moment bounds"),
    ("algebra", "n * dot(x, y), \"bilinear identity", "dot(x, y), \"bilinear identity",
     "bilinear identity"),
    ("moments", "mean == 3 - 2 * kappa / n", "mean == 3 - kappa / n", "expected kurtosis"),
    ("moments", "3 * energy**2 - 2 * fourth", "3 * energy**2 + 2 * fourth", "fourth moment"),
    ("quant", "2 * remainder >= peak", "2 * remainder > peak", "ties away from zero"),
    ("quant", "post = raw / N", "post = raw", "product MSE ratio"),
    ("quant", "limit = (1 << (bits - 1)) - 1", "limit = 1 << (bits - 1)", "ties away from zero"),
]
C = [
    ("algebra", "residue[b] ? 1 : -1",
     "(residue[b] != (n == 12 && !i && !j)) ? 1 : -1", "column orthogonality"),
    ("algebra", "h[i+k][j+k] = -h[i][j]", "h[i+k][j+k] = h[i][j]", "column orthogonality"),
    ("algebra", 'after == mul(n,before), "bilinear', 'after == before, "bilinear', "bilinear invariance"),
    ("moments", "sub(mul(3, scale), mul(2, kappa_num))",
     "sub(mul(3, scale), kappa_num)", "mean kurtosis"),
    ("moments", "pair[i][j] == 6 * n", "pair[i][j] == 3 * n", "paired coefficient"),
    ("quant", "mul(2, remainder) >= scale", "mul(2, remainder) > scale", "RTN ties"),
    ("quant", "(1 << (bits - 1)) - 1", "1 << (bits - 1)", "inconsistent RTN"),
    ("quant", "mul(denominator, WIDTH)", "denominator", "record"),
    ("fwht", "v[j+h] = a - b", "v[j+h] = a + b", "butterfly columns"),
    ("fwht", "0x23au", "0x238u", "record"),
]
AVX = ("fwht", "0xaaaa", "0xaaa8", "AVX-512F parity")
ENDPOINT = ("fwht", "v[i] > limit", "v[i] >= limit", "inclusive endpoint")
SIGN = ("fwht", "signs[i] != -1", "signs[i] < -1", "sign rejection before write")


def inject(source, old, new):
    check(old != new and source.count(old) == 1, f"nonunique edit {old}")
    return source.replace(old, new)


def mutate_python(tmp):
    sources = {p.stem: p.read_text() for p in Path("python").glob("*.py")}
    for unit, old, new, reason in PYTHON:
        for name, text in sources.items():
            content = inject(text, old, new) if unit == name else text
            (tmp / (name + ".py")).write_text(content)
        run(*PY, "-O", "-W", "error", tmp / "certify.py", CORPUS,
            rejection=f"rejected: {reason}")
        print(f"killed Python {unit} {reason}", flush=True)


def mutate_c(tmp):
    have_avx = b"avx512f=1" in run(BUILD / "kernel_test")
    cases = [*C, ENDPOINT, SIGN]
    if have_avx:
        cases.append(AVX)
    else:
        print("skipping AVX-512F mutant on unsupported CPU")
    units = ("main", "algebra", "moments", "quant", "arith", "fwht", "sha256")
    cc = [*shlex.split(os.environ.get("CC", "gcc")), "-std=c11", "-Wall", "-Wextra", "-Werror", "-Ic"]
    san = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
           "-fno-sanitize-recover=all", "-no-pie"]
    for case in cases:
        unit, old, new, reason = case
        path = Path("c", unit + ".c")
        source = tmp / path.name
        source.write_text(inject(path.read_text(), old, new))
        for folder, flags in ((BUILD, ["-O3"]), (BUILD / "san", san)):
            exe = tmp / "mutant"
            if case in (ENDPOINT, SIGN):
                run(*cc, *flags, source, "c/kernel_test.c", "-o", exe)
                run(exe, rejection=reason)
            else:
                objects = [folder / (name + ".o") for name in units if name != unit]
                run(*cc, *flags, source, *objects, "-o", exe)
                mode = "--avx512f" if case == AVX else "--scalar"
                run(exe, mode, CORPUS, rejection=f"rejected: {reason}")
        print(f"killed C {unit} {reason}", flush=True)
    return len(cases)


def main():
    data = CORPUS.read_bytes()
    expected = f"{sha256(data).hexdigest()} {len(data.splitlines())}\n".encode()
    for command in VERIFIERS:
        check(run(*command, CORPUS) == expected, "failed unmutated control")
    seen = set()
    with TemporaryDirectory(dir=BUILD) as work:
        tmp = Path(work)
        bad = tmp / "invalid.txt"
        for name, mutant in corruptions(data):
            key = sha256(mutant).digest()
            check(mutant != data and key not in seen, name)
            seen.add(key)
            bad.write_bytes(mutant)
            for command in VERIFIERS:
                run(*command, bad, rejection="rejected:")
            print(f"killed corpus {name}", flush=True)
        mutate_python(tmp)
        c_count = mutate_c(tmp)
    total = len(seen) + len(PYTHON) + c_count
    trials = 3 * len(seen) + len(PYTHON) + 2 * c_count
    print(f"mutants killed={total}/{total} records={len(seen)} python={len(PYTHON)} "
          f"c={c_count} rejection_trials={trials} sanitizer_errors=0")
    report_peak("mutation")


if __name__ == "__main__":
    main()
