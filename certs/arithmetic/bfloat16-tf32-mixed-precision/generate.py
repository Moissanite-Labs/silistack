"""Produce deterministic fixtures by integer formulas, without importing the verifier."""

from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def binades():
    for name, width, bias in (("BF16", 7, 127), ("FP16", 10, 15), ("TF32", 10, 127)):
        size = 1 << width
        for field in range(2 * bias + 1):
            step = Q(2) ** (max(1, field) - bias - width)
            start = size * step if field else Q(0)
            yield dict(format=name, field=field, first=str(start),
                       last=str(start + (size - 1) * step), ulp=str(step),
                       third=str(start + step / 3), variance=str(2 * step**2 / 9))


def windows():
    # Input exponents specify positive powers of two. Include negative scale exponents.
    for low, high in [(-24, -15), (-21, 10), (-30, 10), (-31, 10),
                      (-24, 15), (-24, 16), (-40, -35), (3, 30)]:
        for floor in (-24, -14):
            first, last = floor - low, 15 - high
            yield dict(low=low, high=high, floor=floor, minimum=str(Q(2)**first),
                       maximum=str(65504 / Q(2)**high),
                       powers=[first, last] if first <= last else [])


def sgd():
    # Map a weight measured in 1/1024 units to its integer mass out of 4**t.
    state = {1024: 1}
    for t in range(1025):
        if t % 64 == 0:
            raw = "".join(f"{w} {state[w]}\n" for w in sorted(state))
            yield dict(step=t, states=len(state), minimum=min(state), maximum=max(state),
                       mean=str(Q(1024 - t, 1024)), distribution=sha256(raw.encode()).hexdigest())
        if t == 1024:
            break
        successor = {}
        for w, mass in state.items():
            # The cell immediately below the current weight can have a different
            # width at a power of two. Use its interior, |w - 1/2|, to select it.
            radius = abs(2 * w - 1)
            gap = 4 if radius > 1024 else 2 if radius > 512 else 1
            move = mass * (4 // gap)
            successor[w - gap] = successor.get(w - gap, 0) + move
            if gap > 1:
                successor[w] = successor.get(w, 0) + 4 * mass - move
        state = successor


def reductions():
    for name, bits in (("BF16", 7), ("FP16", 10), ("FP32", 23)):
        half = Q(1, 2 << bits)
        for cancel in (False, True):
            base = 0 if cancel else 1
            yield dict(format=name, count=256, term=str(half), cancel=cancel,
                       exact=str(base + 256 * half), naive=str(base),
                       kahan=str(base + 256 * half))
        yield dict(format=name, count=1, term=str(half / 2), cancel=True,
                   exact=str(half / 2), naive="0", kahan="0")


def build():
    result = {}
    for rows in (binades, reductions, sgd, windows):
        lines = (json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows())
        result[f"data/{rows.__name__}.jsonl"] = "".join(s + "\n" for s in lines).encode()
    result["SHA256SUMS"] = "".join(
        f"{sha256(blob).hexdigest()}  {name}\n" for name, blob in result.items()
    ).encode()
    return result


if __name__ == "__main__":
    if sys.argv[1:] not in (["--check"], ["--write"]):
        raise SystemExit("usage: generate.py --check|--write")
    for filename, content in build().items():
        path = ROOT / filename
        if sys.argv[1] == "--write":
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise SystemExit(f"reproduction mismatch in {filename}")
    print("fixtures", sys.argv[1], "PASS")
