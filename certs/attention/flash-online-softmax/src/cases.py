"""Small deterministic input families. The first four groups also fit the C domain."""

import sys
from fractions import Fraction as Q
from pathlib import Path
from typing import NamedTuple

if __package__:
    from .online import Mask
else:
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from online import Mask

WIDTHS = (1, 2, 3, 4, 5, 8, 16)
PATTERNS = tuple((w,) for w in WIDTHS) + ((1, 2, 3, 5, 8, 16), (16, 1, 5, 2, 8, 3))
TREES = ("linear", "split")


class Case(NamedTuple):
    name: str
    base: Q
    scores: tuple
    values: tuple
    mask: Mask
    grad: tuple
    shift: Q


def cases():
    # A one-step [2/2] Pade factor at 1 is 19/7. Every gap uses a power
    # of the same factor so multiplication composes exactly.
    groups = (
        (7, 1, 2), (17, 4, 2), (33, 9, 2), (65, 17, 2),
        (15, 2, Q(3, 2)), (24, 3, Q(19, 7)), (37, 5, 4),
        (41, 7, Q(257, 256)), (19, 8, Q(5, 3)),
    )
    for i, (n, d, base) in enumerate(groups):
        q = n - 3
        blocks = frozenset(k for k in range((n + 2) // 3) if k % 3 != 1)
        masks = (
            ("dense", Mask()),
            ("causal", Mask(q)),
            ("window", Mask(q, 4)),
            ("sink", Mask(q, 3, 1)),
            ("sparse", Mask(block_size=3, blocks=blocks)),
            ("hybrid", Mask(q, 5, 2, 3, blocks)),
            ("empty", Mask(-1)),
        )
        for h, (kind, mask) in enumerate(masks):
            offset = 0 if i < 4 else Q(3 - h, 11)
            scores = tuple((13 * j + j * j + h * 5 + 3 * i) % 25 - 12 + offset
                           for j in range(n))
            values = tuple(
                tuple(Q((j * (k + 11) + 7 * k + i * 5 + h) % 61 - 30,
                        1 if i < 4 else 1 + (j + k) % 7) for k in range(d))
                for j in range(n)
            )
            grad = tuple(Q((13 * k + h + i) % 17 - 8, k + 2) for k in range(d))
            shift = Q((-1) ** h * (10**(i + 1) + h), 13 + i)
            yield Case(f"{kind}-{n}", Q(base), scores, values, mask, grad, shift)
