"""Construct overflow records using just the vertices of the input boxes."""

import json
from itertools import product


def record(bits, kind, width):
    endpoints = (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
    zeros = {
        "signed": ((0,), (8,)),
        "unsigned": ((0,), (0,)),
        "centered": (endpoints, (0, 15)),
    }
    # All weights are stored as offset or unsigned codes.
    products = {}
    for u, q, za, z in product(endpoints, (0, 15), *zeros[kind]):
        products[(u - za) * (q - z)] = [u, q, za, z]
    low, high = min(products), max(products)
    half = 2 ** (width - 1)
    safe = min(half // -low, (half - 1) // high)
    extreme = max((high, low), key=abs)
    total = (safe + 1) * extreme
    return dict(bits=bits, kind=kind, width=width, low=low, high=high, safe=safe,
                operands=products[extreme], total=total, wrap=(total + half) % (2 * half) - half)


if __name__ == "__main__":
    for args in product((8, 16), ("signed", "unsigned", "centered"), (16, 32, 64)):
        print(json.dumps(record(*args), sort_keys=True, separators=(",", ":")))
