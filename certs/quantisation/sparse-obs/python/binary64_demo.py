"""Non-verifying control. Intentionally use ordinary binary64 arithmetic here."""

from math import sqrt
from pathlib import Path


def main():
    corpus = Path(__file__).resolve().parents[1] / "data" / "certificates.txt"
    line, = (s for s in corpus.read_text("ascii").splitlines() if s.startswith("ILL "))
    fields = line.split()
    a, b, c = (float(fields[i]) for i in (1, 2, 6))
    # Leading 2x2 block. Both subtractions lose a small positive remainder.
    l21 = b / sqrt(a)
    chol = c - l21 * l21
    schur = c - b * (b / a)
    variance = 1.0 / schur if schur else "undefined"
    print("binary64 control only")
    print("Cholesky second radicand =", chol)
    print("naive inverse G[1,1] =", variance)
    print("stored rational second pivot =", fields[22])


if __name__ == "__main__":
    main()
