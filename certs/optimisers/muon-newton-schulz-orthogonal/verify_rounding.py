"""Certify each word by exact midpoint inequalities on adjacent normal numbers."""

import json
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

# Total width, significand precision including the hidden bit, exponent bias.
FORMATS = {"bfloat16": (16, 8, 127), "binary16": (16, 11, 15), "binary32": (32, 24, 127)}
MAPS = {"cubic": (3, -1, 0, 2), "pade5": (15, -10, 3, 8), "muon": (6889, -9550, 4063, 2000)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=4096)
def decode(bits, precision, bias):
    """Decode an unsigned normal magnitude in the range of these traces."""
    unit = 1 << (precision - 1)
    exponent, mantissa = divmod(bits, unit)
    require(1 <= exponent <= 2 * bias, "unexpected exponent")
    return Fraction(unit + mantissa, unit) * Fraction(2) ** (exponent - bias)


def rounded(word, layout, source):
    width, precision, bias = layout
    require(isinstance(word, str) and len(word) == 2 + width // 4, "word length")
    code = int(word, 16)
    require(word == f"{code:#0{width // 4 + 2}x}", "word encoding")
    negative, bits = divmod(code, 1 << (width - 1))
    require(negative == (source < 0), "sign mismatch")
    low, center, high = (decode(i, precision, bias) for i in range(bits - 1, bits + 2))
    y = 2 * abs(source)
    if bits % 2:
        require(low + center < y < center + high, "odd word outside rounding cell")
    else:
        require(low + center <= y <= center + high, "even word outside rounding cell")
    return -center if negative else center


def check(row, t, label, fmt):
    require(set(row) == {"input", "polynomial", "format", "exact", "words", "steps"}, "schema")
    require((row["input"], row["polynomial"], row["format"]) == (str(t), label, fmt), "case")
    a, b, c, d = MAPS[label]
    square = t * t
    exact = t * (a + square * (b + c * square)) / d
    require(row["exact"] == str(exact), "exact value")
    words = row["words"]
    fields = {"a", "b", "t", "t2", "t3", "at", "bt3", "out", "reference", "coeff_only"}
    if c:
        fields.update({"c", "t5", "ct5", "partial"})
    require(isinstance(words, dict) and set(words) == fields, "word set")

    def verify(name, source):
        return rounded(words[name], FORMATS[fmt], source)

    require(verify("t", t) == t, "input must be exactly representable")
    verify("reference", exact)
    aa = verify("a", Fraction(a, d))
    bb = verify("b", Fraction(b, d))
    cc = verify("c", Fraction(c, d)) if c else 0
    verify("coeff_only", t * (aa + square * (bb + cc * square)))

    t2 = verify("t2", square)
    t3 = verify("t3", t * t2)
    total = verify("at", aa * t) + verify("bt3", bb * t3)
    if c:
        total = verify("partial", total) + verify("ct5", cc * verify("t5", t2 * t3))
    require(verify("out", total) > 0 and exact > 0, "positive step-count domain")
    distance = int(words["out"], 16) - int(words["reference"], 16)
    require(type(row["steps"]) is int and distance == row["steps"], "incorrect step count")


def mutations(row):
    for key, word in row["words"].items():
        flipped = hex(int(word, 16) ^ 1)
        yield {**row, "words": {**row["words"], key: flipped}}
    for key in ("input", "format", "polynomial", "exact"):
        yield {**row, key: ""}
    yield {**row, "steps": row["steps"] + 1}


def main():
    inputs = [Fraction(i, 256) for i in range(240, 256)]
    inputs.extend(Fraction(j, 128) for j in range(128, 137))
    source = Path(__file__).parent / "data" / "rounding.jsonl"
    lines = source.read_bytes().splitlines(keepends=True)
    require(len(lines) == 225, "incomplete trace set")
    rejected = 0
    words = 0
    drift = {}
    for line, case in zip(lines, product(inputs, MAPS, FORMATS)):
        row = json.loads(line)
        expected = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        require(line == expected.encode("ascii"), "noncanonical record")
        check(row, *case)
        words += len(row["words"])
        t, label, fmt = case
        if t == Fraction(123, 128) and label == "muon":
            drift[fmt] = row["steps"]
            require(row["words"]["out"] != row["words"]["coeff_only"], "lost arithmetic drift")
        for damaged in mutations(row):
            try:
                check(damaged, *case)
            except ValueError:
                rejected += 1
            else:
                raise RuntimeError(f"accepted corrupted trace {case}")
    require(drift == {"bfloat16": -9, "binary16": 6, "binary32": 1}, "lost witness")
    print(f"rounding PASS traces={len(lines)} words={words} mutations={rejected}")


if __name__ == "__main__":
    main()
