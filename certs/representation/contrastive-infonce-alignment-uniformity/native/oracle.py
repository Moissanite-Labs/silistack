"""Check every emitted batch using unbounded integer arithmetic."""

from operator import mul
from pathlib import Path
import subprocess
import sys


def check(line):
    k, d, q, *values = map(int, line.split())
    if not (4 <= k <= 64 and k % 2 == 0 and 1 <= d <= 256 and 1 <= q <= 2048):
        raise ValueError("invalid batch dimensions or denominator")
    if len(values) != k*d + k*k + 3 + k:
        raise ValueError("incomplete or overlong batch")

    rows = [values[i*d:(i+1)*d] for i in range(k)]
    gram = [[sum(map(mul, x, y)) for y in rows] for x in rows]
    if any(gram[i][i] != q*q for i in range(k)):
        raise ValueError("row outside the sphere")
    entries = [g for row in gram for g in row]
    potential = sum(g*g for g in entries)
    if d * potential < k*k*q**4:
        raise ValueError("Welch inequality failed")
    alignment = sum((x-y)**2 for i, row in enumerate(rows)
                    for x, y in zip(row, rows[i ^ 1]))
    off = sum(g for i, row in enumerate(gram) for j, g in enumerate(row) if i != j)
    margins = [row[i ^ 1] - max(g for j, g in enumerate(row) if j // 2 != i // 2)
               for i, row in enumerate(gram)]
    if values[k*d:] != entries + [potential, alignment, off] + margins:
        raise ValueError("incorrect kernel output")
    return k, d


def check_input(executable):
    valid = b"4 1 2048\n+2048 2048 -2048\t-2048"
    dense = b"64 256 2048 " + b"-128 " * (64 * 256)
    for batch in (valid, dense):
        result = subprocess.run([executable, "--input"], input=batch, check=True,
                                capture_output=True, timeout=10)
        if result.stderr or result.stdout.count(b"\n") != 1:
            raise ValueError("unexpected diagnostics or record count")
        if list(map(int, result.stdout.split()[:len(batch.split())])) != list(map(int, batch.split())):
            raise ValueError("batch changed during input")
        check(result.stdout)
    invalid = (
        b"", b"4 2", b"3 1 1 1 1 1", b"5 1 1 1 1 1 1 1", b"66 1 1",
        b"4 257 1", b"4 0 1", b"4 1 0 0 0 0 0", b"4 1 -1 1 1 1 1",
        b"4 1 1 2 1 1 1", b"4 1 1 0 1 1 1", b"4 1 1 1 1 1",
        b"4 1 1 1 1 1 -", b"4 1 1 1 1 1 0.1", b"4 1 1 1 1 1 00000000001",
        b"9999999999999", valid + b" 1", valid + b"\x00", valid + b"!!!",
        b" " * 131072 + valid,
    )
    for batch in invalid:
        result = subprocess.run([executable, "--input"], input=batch, capture_output=True,
                                timeout=10)
        if result.returncode != 2 or result.stdout or not result.stderr:
            raise ValueError(f"incorrect rejection of {batch[:40]!r}")


def main():
    build = Path(__file__).resolve().parent / "build"
    if sys.argv[1:] == ["--san-input"]:
        check_input(build / "san" / "verify")
        return
    if sys.argv[1:]:
        raise SystemExit("usage: oracle.py [--san-input]")
    executable = build / "verify"
    check_input(executable)
    shapes = set()
    count = 0
    with subprocess.Popen([executable, "--emit"], stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            try:
                shapes.add(check(line))
            except ValueError as problem:
                raise ValueError(f"batch {count}: {problem}") from problem
            count += 1
    if proc.returncode or count != 4096:
        raise SystemExit(f"incomplete stream ({count} batches, status {proc.returncode})")
    if {d % 16 for _, d in shapes} != set(range(16)) or (
            {k % 16 for k, _ in shapes} != set(range(0, 16, 2))):
        raise SystemExit("missing tail lengths")
    print(f"Integer oracle: batches={count} shapes={len(shapes)} differing_bits=0")


if __name__ == "__main__":
    main()
