"""Print exact row fixtures for the native verifier.

Each block starts with the row and column counts and a line of activations.
Each row gives its signed dot product, packed bytes and unpadded trit string.
"""

from itertools import product
import json
from pathlib import Path
from random import Random


BOUNDARIES = (4, 5, 8, 16, 32, 40, 64, 80, 160, 259, 320, 1024, 1280)
WIDTHS = sorted({1, 2} | {k + d for k in BOUNDARIES for d in (-1, 0, 1)})
PACKED = {
    group: sum((q + 1) * 3**j for j, q in enumerate(group))
    for group in product((-1, 0, 1), repeat=5)
}


def emit(x, rows, expected=None):
    k = len(x)
    print(len(rows), k)
    print(*x)
    for i, row in enumerate(rows):
        # The reference dot uses the original full-width integers. Only
        # the byte representation sees the neutral padding trits.
        dot = sum(q * a for q, a in zip(row, x, strict=True))
        if expected is not None and dot != expected[i]:
            raise ValueError("fixture disagrees with the certified integer total")
        padded = tuple(row) + (0,) * (-k % 5)
        codes = [PACKED[padded[j:j + 5]] for j in range(0, k, 5)]
        print(dot, *codes, "".join("-0+"[q + 1] for q in row))


def main():
    rng = Random(158)
    # Rotate a complete codebook independently through each of 32 lanes.
    groups = sorted(PACKED, key=PACKED.get)
    wide = [
        tuple(q for lane in range(32) for q in groups[(i + 37 * lane) % 243])
        for i in range(243)
    ]
    emit([rng.randint(-127, 127) for _ in range(160)], wide)

    # Replay the rational example and both orders of each rounding witness.
    root = Path(__file__).resolve().parents[1].joinpath("certificates")
    exact = json.loads(root.joinpath("quantisation.json").read_bytes())
    emit(exact["absmax_activations"]["codes"], exact["absmean_quantisation"]["trits"],
         exact["multiplier_free_dot"]["sums"])
    for record in json.loads(root.joinpath("binary32.json").read_bytes()).values():
        for order, total in zip(record["orders"], record["integer_totals"], strict=True):
            emit([record["activations"][i] for i in order],
                 [[record["trits"][i] for i in order]], [total])

    for k in WIDTHS:
        fixed = [
            (1,) * k, (-1,) * k, (0,) * k,
            tuple(1 - 2 * (j % 2) for j in range(k)),
            tuple(j % 3 - 1 for j in range(k)),
            (1,) + (0,) * (k - 1), (0,) * (k - 1) + (-1,),
            tuple(rng.randint(-1, 1) for _ in range(k)),
        ]
        for a in (127, -127, 0):
            emit([a] * k, fixed)
        x = [rng.randint(-127, 127) for _ in range(k)]
        varied = [tuple(rng.randint(-1, 1) for _ in range(k)) for _ in range(168)]
        emit(x, fixed + varied)
    print(0, 0)


if __name__ == "__main__":
    main()
