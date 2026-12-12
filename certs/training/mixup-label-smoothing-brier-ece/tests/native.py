"""Exercise the binary protocol and inject faults into compilable kernels."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


SCALAR = (
    ("i < rate / 32", "i <= rate / 32"),
    ("square(p - q) + square(u - r)", "square(p + q) + square(u - r)"),
    ("bp == bu ? abs", "bp != bu ? abs"),
    ("D - s) * p", "D + s) * p"),
    ("l == D / 2", "l < D / 2"),
    ("3 * x - 2 * y", "3 * x + 2 * y"),
    ("distance % 4 == 2 && steps % 2 != 0", "distance % 4 == 2 && steps % 2 == 0"),
    ("y - 10000000", "y + 10000000"),
)
VECTOR = (
    ("const Vec pooled = (p == u)", "const Vec pooled = (p != u)"),
    ("2*m*(D - m)", "2*m*(D + m)"),
    ("(p >> 4) + (p == D)", "(p >> 4) - (p == D)"),
    ("FACTOR(p, 96)", "FACTOR(p, 64)"),
    ("2*error*error", "3*error*error"),
    ("l*l + other*other", "l*l - other*other"),
    ("(l - other)*(3*x - 2*y)", "(l - other)*(3*x + 2*y)"),
    ("((tx == ty) & 8)", "((tx != ty) & 8)"),
    ("((tx > ty) & 1)", "((tx >= ty) & 1)"),
    ("1 + ((offset >> 2) & 1)", "1 + ((offset >> 2) & 0)"),
    ("(y >= 0) & (17500000 - y)", "(y > 0) & (17500000 - y)"),
    ("scalar_span(i, n, in, out);", "scalar_span(i + 1, n, in, out);"),
)
BATCH = (
    ("bins[min(v // 16, 7)] +=", "bins[min(v // 32, 7)] +="),
    ("target = (D - s, s)", "target = (D - s, 0)"),
    ("lam * a + (D - lam) * b", "lam * a - (D - lam) * b"),
    ("int(lam == D - lam)", "int(lam != D - lam)"),
    ("round(confidence * 2**24)", "int(confidence * 2**24)"),
    ("varying - 1", "varying + 1"),
)


def invoke(exe, table, status, engines=(), optional=()):
    result = subprocess.run([exe, table], text=True, capture_output=True, timeout=60)
    lines = result.stderr.splitlines()
    if result.returncode != status or any("runtime error" in s or "Sanitizer" in s for s in lines):
        raise RuntimeError(f"{exe} exit={result.returncode}, expected={status} {result.stderr}")
    if status == 2 and (len(lines) != 1 or not lines[0].startswith("invalid ")):
        raise RuntimeError(f"unexpected input error {result.stderr}")
    if status == 1:
        seen = {line.split(" mismatch row=")[0] for line in lines}
        if not set(engines) <= seen <= (set(engines) | set(optional)):
            raise RuntimeError(f"wrong rejection for {exe}: {result.stderr}")
    if status == 0 and (lines or "differing_bits=0 engines=" not in result.stdout):
        raise RuntimeError(f"invalid baseline {result}")
    return result.stdout


def fixtures(exe, engines, table, root):
    with table.open("rb") as stream:
        block = stream.read(12 + 17 * 136)
    first = block[:12 + 136]
    single = first[:8] + struct.pack("<i", 1) + first[12:]
    fixture = root / "fixture.bin"
    fixture.write_bytes(single)
    invoke(exe, fixture, 0)

    def alter(index, value):
        blob = bytearray(single)
        struct.pack_into("<i", blob, 12 + 4 * index, value)
        return blob

    invalid = [b"", single[:11], b"X" + single[1:], single[:-1], single + b"X",
               alter(-1, 0), alter(-1, -1), alter(-1, 2**20 + 1), alter(-1, 2)]
    for column, (low, high) in enumerate([(64, 128)] * 2 + [(0, 128)] * 2 +
                                         [(0, 64), (0, 128)] + [(-32, 32)] * 2):
        invalid.extend((alter(column, low - 1), alter(column, high + 1)))
    invalid.extend((alter(2, 31), alter(3, 33), alter(6, -2**31), alter(7, 2**31 - 1)))
    for blob in invalid:
        fixture.write_bytes(blob)
        invoke(exe, fixture, 2)
    # Each column is corrupted once in a complete vector and once in the tail.
    block = block[:8] + struct.pack("<i", 17) + block[12:]
    fixture.write_bytes(block)
    invoke(exe, fixture, 0)
    for j in range(26):
        for i in (0, 16):
            damaged = bytearray(block)
            damaged[12 + i * 136 + 4 * (8 + j)] ^= 1
            fixture.write_bytes(damaged)
            invoke(exe, fixture, 1, engines)
    print(f"{exe} invalid tables {len(invalid)}/{len(invalid)} rejected, answers 52/52 killed")


def edited(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"ambiguous mutation: {before}")
    return source.replace(before, after)


def batch_mutants(exe, engines, root):
    source = Path("batch.py").read_text(encoding="utf-8")
    source = edited(source, "COUNT = 2**18 + 239", "COUNT = 16397")
    for pair in (None, *BATCH):
        code = source if pair is None else edited(source, *pair)
        (root / "batch.py").write_text(code, encoding="utf-8")
        subprocess.run([sys.executable, "-I", "-B", "batch.py"], cwd=root,
                       stdout=subprocess.DEVNULL, check=True)
        invoke(exe, root / "table.bin", 0 if pair is None else 1, engines)
    print(f"batch source {len(BATCH)}/{len(BATCH)} killed")


def kernel_mutants(compiler, engines, table, root):
    scalar = Path("native/kernels.c").read_text(encoding="utf-8")
    vector = Path("native/vector.h").read_text(encoding="utf-8")
    mutations = [("scalar", pair) for pair in SCALAR]
    if len(engines) > 1:
        mutations.extend(("vector", pair) for pair in VECTOR)
    else:
        print("vector mutation tests unavailable on this processor")

    def inject(case):
        index, (kind, pair) = case
        path = root / str(index)
        path.mkdir()
        a, b = scalar, vector
        if kind == "scalar":
            a = edited(a, *pair)
        else:
            b = edited(b, *pair)
        (path / "kernels.c").write_text(a, encoding="utf-8")
        (path / "vector.h").write_text(b, encoding="utf-8")
        exe = path / "verify"
        subprocess.run([*compiler, "-I", "native", "native/main.c", path / "kernels.c",
                        "-o", exe], check=True)
        if kind == "scalar":
            # A scalar fault can also affect the final incomplete vector.
            invoke(exe, table, 1, engines[:1], optional=engines[1:])
        else:
            invoke(exe, table, 1, engines[1:])

    # Only the independent builds overlap. The benchmark runs separately.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(inject, enumerate(mutations)))
    print(f"native source {len(mutations)}/{len(mutations)} killed, engines={','.join(engines)}")


def main():
    exe, compiler = sys.argv[1:]
    table = Path("build/table.bin")
    baseline = invoke(exe, table, 0)
    print(baseline, end="")
    engines = baseline.strip().split("engines=")[1].split(",")
    with TemporaryDirectory(dir="build") as directory:
        root = Path(directory)
        fixtures(exe, engines, table, root)
        if exe == "build/verify":
            batch_mutants(exe, engines, root)
        kernel_mutants(shlex.split(compiler), engines, table, root)


if __name__ == "__main__":
    main()
