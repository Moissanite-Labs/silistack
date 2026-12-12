"""Write exact reference vectors. The C verifier independently derives every output."""
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
import json
import sys


LIMIT = (1 << 63) - 1
WIDTHS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65)
DEFAULT = Path(__file__).with_name("data") / "native.jsonl"


def case(number):
    group, i = divmod(number, len(WIDTHS))
    width = WIDTHS[i]
    rows = 1 + number % 4
    count = rows * width
    k = (count, 1, 0, min(7, count), (count + 1) // 2)[number % 5]
    theta = (2, 3, 65537, 3037000499)[(i // 2 + group) % 4]
    num, den = ((1, 2), (1, 1), (0, 7), (3, 7), (17, 19))[number % 5]
    ceiling = LIMIT // max(den, width)
    peak = min(10, ceiling) if group == 0 else ceiling
    z, seen, masses, beam, tokens = [], [], [], [], []
    for row in range(rows):
        # Every third row has an all-way score tie, including the signed minimum.
        tied = row % 3 == 0 and group == 1
        beam.append(-1 if tied else -row * 2**34)
        order = [(peak * ((13 * j + row) % 8)) // 8 for j in range(width)]
        order[0] = peak
        masses.extend(sorted(order, reverse=True))
        for j in range(width):
            repeated = (row + j + i // 2) % 2
            factor = theta ** (1 + repeated)
            seen.append(repeated)
            z.append((-(2**63 // factor), -1, 0, 1, LIMIT // theta,
                      -min(2**40 + j, LIMIT // factor), LIMIT if repeated else 7)[(row + j + i) % 7])
            tokens.append(-LIMIT if tied else -((j * 19 + row) % 11) * (1 + 2**32))
    # Keep a frontier of equal masses, a strict miss, and an exact cumsum hit.
    target = (1, peak, sum(masses[:width // 2 + 1]),
              min(LIMIT, 1 + sum(masses[:width])))[number % 4]
    if number == 0:
        z[0], masses[0], num, den, target = -(1 << 62), 1, LIMIT, LIMIT, 1
    if number == 5:
        z[:4], seen[:4] = [-1, 1, -1, 1], [1, 1, 0, 0]
        masses[:width] = [8, 4, 4, 3, 2, 1, 0]
        target = 12
    if number == 6:
        # Kraft equality holds for the three beam weights and for each token row.
        beam, k = [-1, -2, -2], 5
        tokens = [-1, -2, -3, -4, -5, -6, -7, -7] * rows
    if number == 12:
        # A complete dyadic codebook (log base two). All 32 leaves tie.
        beam, k = [0], 7
        tokens = [-5] * width
    if number == 16:
        # A single INT64_MIN score is a legitimate result, even when k = n.
        k = count
    if number >= 28:
        # Four strict cumulative rounding flips, scaled to integral inputs.
        unit = 1 << (26 if number < 30 else 10)
        sign = 1 if number % 2 == 0 else -1
        head = [unit // 2] + [unit // 8 + sign * 2] * 3
        rest = unit - sum(head)
        row0 = head + ([rest] if sign > 0 else [rest // 2] * 2)
        masses[:width] = row0 + [0] * (width - len(row0))
        target = 7 * unit // 8 + sign * 4
    if number == 31:
        # theta^2 needs both halves of a 64-bit lane.
        theta = 3037000499
        seen = [j % 2 for j in range(count)]
        z = [(-1 if j % 4 == 1 else 1) if j % 2 else -3037000499 for j in range(count)]

    kept, prefix, lengths = [], [], []
    for start in range(0, count, width):
        p = masses[start:start + width]
        kept.extend(int(Fraction(m, max(p)) >= Fraction(num, den)) for m in p)
        sums = list(accumulate(p))
        prefix.extend(sums)
        lengths.append(1 + sum(total < target for total in sums))
    masked = [v if bit else -(1 << 63) for v, bit in zip(z, kept)]
    penalty = []
    for v, bit in zip(z, seen):
        adjusted = Fraction(v)
        if bit:
            adjusted = adjusted / theta if v >= 0 else adjusted * theta
        penalty.append((theta * adjusted).numerator)
    scores = [v + beam[j // width] for j, v in enumerate(tokens)]
    indices = sorted(range(count), key=lambda j: (-scores[j], j))[:k]
    return dict(id=number, shape=[rows, width, k], filter=[theta, num, den, target],
                logits=z, repeated=seen, mass=masses, beam=beam, token=tokens,
                keep=kept, masked=masked, penalty=penalty, prefix=prefix,
                lengths=lengths, scores=scores, indices=indices)


def main(path):
    with path.open("w", encoding="ascii", newline="\n") as out:
        for number in range(2 * len(WIDTHS)):
            print(json.dumps(case(number), separators=(",", ":")), file=out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
