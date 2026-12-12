"""Construct the cost and obstruction certificates from closed forms."""

import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def geometry():
    axes = (
        (80, 108, 132, 144), (1, 2, 4, 8), (8, 16, 32, 64),
        (1, 2, 4, 8), (1, 2, 4, 8, 16, 32, 64), (64, 128, 256),
    )
    for sm, b, h, g, p, d in product(*axes):
        q = b * h
        base = min(sm, q)
        active = min(sm, q * p)
        traffic = 4 * (q // g) * d
        scratch = 4 * q * p * (d + 2)
        overhead = 2 * scratch
        critical = F(20 * overhead, traffic)
        crossing = None if active == base else F(overhead * active, traffic * (active - base))
        yield {
            "shape": [sm, b, h, g, p, d],
            "saturation": (sm + q - 1) // q,
            "utilization": str(F(active, sm)),
            "kv_per_token": traffic,
            "buffer": scratch,
            "reduction": overhead,
            "critical": str(critical),
            "first_below": int(critical) + 1,
            "break_even": None if crossing is None else str(crossing),
            "levels": (p - 1).bit_length(),
            "speedup": [
                str(F(traffic * n * active, traffic * n * base + overhead * active))
                for n in (1024, 4096, 16384, 65536, 131072)
            ],
        }


def obstructions():
    # One singleton sink. All other splits have r identical background tokens.
    for p, r, gap, scale in product(
            (2, 4, 8, 16, 64, 256, 1024, 4096), (1, 7, 257),
            (24, 64, 192), (1, 10**12)):
        n = 1 + (p - 1) * r
        share = F(1 << gap, (1 << gap) + n - 1)
        yield {
            "kind": "sink", "p": p, "r": r, "gap": gap, "scale": scale,
            "share": str(share),
            "uniform_error": str(scale * (share - F(1, p))),
            "count_error": str(scale * (share - F(1, n))),
        }
    for e, masked in product((-200, -17, -1, 0, 4), (1, 3, 15)):
        mass = F(2) ** e
        yield {
            "kind": "padding", "exponent": e, "masked": masked,
            "phantom_mass": str(mass + masked),
            "phantom_output": str(3 * mass / (mass + masked)),
        }
    for gap, bits in ((126, 0x00800000), (127, 0x00400000), (148, 2),
                      (149, 1), (150, 0), (151, 0), (200, 0)):
        yield {
            "kind": "shift", "gap": gap, "bits": bits,
            "exact_output": str(F(1, 2**gap + 1)),
        }
    yield {"kind": "cancellation", "gap": 148, "lost_bits": 0, "retained_bits": 1}
    yield {"kind": "overflow", "logit": 89, "bits": 0x7f800000}
    yield {"kind": "absorption", "large": 100000000, "ones": 8,
           "sequential": 100000000, "grouped": 100000008}


def main():
    DATA.mkdir(exist_ok=True)
    for name, rows in (("geometry", geometry()), ("obstructions", obstructions())):
        with (DATA / (name + ".jsonl")).open("w", encoding="ascii", newline="\n") as out:
            for row in rows:
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=out)


if __name__ == "__main__":
    main()
