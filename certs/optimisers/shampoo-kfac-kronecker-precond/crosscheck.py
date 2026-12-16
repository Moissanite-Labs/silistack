"""Reconcile the complete native scalar run with the exact matrix oracle."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from exact import add, eye, kron, mm, mv, outer, require, scale, sub, tr, vec


def matrix(row, start):
    return [row[i:i+3] for i in range(start, start+9, 3)]


def verify(row):
    require(len(row) == 66, "native row length")
    a, x, b, axb, g, uw, wv = [matrix(row, i) for i in (0, 9, 18, 27, 36, 48, 57)]
    h = row[45:48]
    require(all(abs(i) <= 64 for i in row[:27]) and all(abs(i) <= 2 for i in row[36:48]),
            "native input bounds")
    require(mv(kron(tr(b), a), vec(x)) == vec(axb), "native vectorisation")
    # U = 32 Y, V = 32 Z. Clear the common denominator 2 * 32^3 once.
    u = add(mm(g, tr(g)), scale(4, eye(3)))
    v = add(outer(h, h), scale(32, eye(3)))
    w = sub(scale(3*32**2, eye(3)), mm(v, u))
    require(mm(u, w) == uw and mm(w, v) == wv, "native coupled step")


def main():
    dump = subprocess.check_output([ROOT.joinpath("native", "build", "engine"), "--dump"])
    lines = dump.splitlines()
    require(len(lines) == 16384 and len(set(lines)) == len(lines), "missing or repeated cases")
    for line in lines:
        verify(list(map(int, line.split())))
    print(f"Exact Python oracle matched {len(lines)} native cases for each kernel.")


if __name__ == "__main__":
    main()
