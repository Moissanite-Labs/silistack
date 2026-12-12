"""Check canonical bytes, exact parity, boundary cases and error exits."""

import ast
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from support import BUILD, CORPUS, PY, check, report_peak, run

COUNTS = dict(HIC=1, MATRIX=11, ROW=570, PAIR=33, SPIKE=11, WALSH=1, TENSOR=5, CUBE=4,
              MEAN=12, PRODUCT=2, QUANT=32, KERNEL=15)


def lint():
    for path in [*Path("python").glob("*.py"), *Path("tests").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            check(not isinstance(node, ast.Assert), f"optimization-sensitive check in {path}")
            if isinstance(node, ast.Constant):
                check(type(node.value).__name__ not in ("float", "complex"),
                      f"inexact literal in {path}")
            if isinstance(node, ast.Name):
                check(node.id not in ("float", "complex"), f"inexact type in {path}")
    for path in [*Path("c").glob("*.[ch]"), *Path("tests").glob("*.c")]:
        check(not re.search(r"\b(float|double|assert)\b", path.read_text()), f"unsafe type in {path}")


def test_c(directory, expected):
    kernel = run(directory / "kernel_test")
    print(directory, kernel.decode().strip())
    modes = [[], ["--scalar"]]
    if b"avx512f=1" in kernel:
        modes.append(["--avx512f"])
    else:
        run(directory / "verify", "--avx512f", CORPUS, rejection="AVX-512F unavailable")
    for args in modes:
        check(run(directory / "verify", *args, CORPUS) == expected, "C digest mismatch")
    limits = directory / "limits"
    check(run(limits, "valid") == b"accepted\n", "wide boundaries")
    for op, cause in zip(("add", "sub", "mul", "neg"),
                         ("addition", "subtraction", "multiplication", "subtraction")):
        run(limits, op, rejection=f"rejected: {cause} overflow")
    samples = [bytes((j*31+9) % 256 for j in range(n))
               for n in (0, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, 1000)]
    hashes = b"".join(sha256(v).hexdigest().encode() + b"\n" for v in samples)
    check(run(limits, "sha") == hashes, "SHA-256 padding")
    print(directory, f"verification_modes={len(modes)} wide_cases=5 hash_cases={len(samples)}")
    return len(modes)


def main():
    lint()
    data = CORPUS.read_bytes()
    lines = data.splitlines()
    counts = Counter(line.partition(b" ")[0].decode() for line in lines)
    check(counts == COUNTS, "unexpected record counts")
    expected = f"{sha256(data).hexdigest()} {len(lines)}\n".encode()
    fresh = BUILD / "regenerated.txt"
    check(run(*PY, "python/certify.py", "--generate", fresh) == expected
          and fresh.read_bytes() == data, "regeneration mismatch")
    for flags in (["-B"], ["-O", "-B"], ["-B", "-W", "error"], ["-O", "-B", "-W", "error"]):
        check(run(sys.executable, "-I", *flags, "python/certify.py", CORPUS) == expected,
              "Python parity")
    boundary = run(*PY, "-W", "error", "tests/boundary.py")
    check(run(*PY, "-O", "-W", "error", "tests/boundary.py") == boundary, "optimized edges")
    print(boundary.decode().strip())
    modes = sum(test_c(d, expected) for d in (BUILD, BUILD / "san"))
    print(f"byte-identical outputs Python=4 C={modes} bytes={len(data)}")
    print(expected.decode().strip())
    report_peak("verification")


if __name__ == "__main__":
    main()
