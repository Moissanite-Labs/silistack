"""Check finite RNE cases independently on the 2^-149 integer lattice."""

from bisect import bisect_left
from fractions import Fraction
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import sys


UNIT = 1 << 149
# fraction bits, exponent bias, largest finite positive encoding
LAYOUT = {"bf16": (7, 127, 0x7F7F), "fp16": (10, 15, 0x7BFF),
          "fp32": (23, 127, 0x7F7FFFFF)}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def ticks(name, bits):
    """Magnitude of a positive encoding, measured in binary32 subnormals."""
    p, bias, maximum = LAYOUT[name]
    require(0 <= bits <= maximum, "nonfinite magnitude")
    exponent = bits >> p
    if exponent == 0:
        return bits << (150 - bias - p)
    significand = (1 << p) | (bits & ((1 << p) - 1))
    return significand << (149 + exponent - bias - p)


@cache
def nearest(name, value):
    """Find the two bracketing codes, then minimize distance and parity."""
    codes = range(LAYOUT[name][2] + 1)
    right = bisect_left(codes, abs(value), key=lambda b: ticks(name, b))
    require(right < len(codes), "outside finite probe range")
    neighbors = range(max(right - 1, 0), right + 1)
    best = min(neighbors, key=lambda b: (abs(ticks(name, b) - abs(value)), b % 2))
    return best | (0x8000 if value < 0 else 0)


def exact_master(value):
    # Exhibit a binary32 bit string that decodes to the exact target.
    shift = max(0, abs(value).bit_length() - 24)
    word = (shift << 23) + (abs(value) >> shift)
    require(ticks("fp32", word) == abs(value), "inexact master step")
    return word | (0x80000000 if value < 0 else 0)


def required_cases():
    # Raw anchors for 1, 5/4, the normal boundary, and min subnormal exponent.
    for name, one, initial, edge, depth in (("bf16", 0x3F80, 0x3FA0, 128, 133),
                                            ("fp16", 0x3C00, 0x3D00, 1024, 24)):
        tiny = Fraction(1, 1 << depth)
        for sign in (0, 0x8000):
            for grad in ("3/4", "-3/4"):
                yield name, initial | sign, grad, "1/8192", 4096
                inward = (grad == "3/4") == (sign == 0)
                if not inward:
                    yield name, 3 | sign, grad, str(tiny / 4), 4096
                for code in (1, edge - 1, edge, one, one + 1):
                    spacing = tiny if code <= edge else Fraction(1, edge)
                    if code == one and inward:
                        spacing /= 2
                    for part in (1, 2, 3):
                        yield name, code | sign, grad, str(part * spacing / 4), 1


def prove(name, start, grad, eta, steps):
    scaled = Fraction(eta) * UNIT
    require(scaled.denominator == 1, "off lattice")
    delta = scaled.numerator * (1 if Fraction(grad) > 0 else -1)
    sign = -1 if start & 0x8000 else 1
    code = start & 0x7FFF
    x = sign * ticks(name, code)
    toward = code - (1 if delta * sign > 0 else -1)
    gap = abs(ticks(name, toward) - abs(x))
    twice = 2 * abs(delta)
    predicted = twice < gap or (twice == gap and code % 2 == 0)
    cast = nearest(name, delta)
    if steps > 1:
        require(twice < gap, "missing strict margin")
        expected_size = 0 if code == 3 else abs(delta)
        require(ticks(name, cast & 0x7FFF) == expected_size, "wrong underflow class")

    exact_master(x)
    exact_master(delta)
    digest = sha256()
    direct = start
    stalls = 0
    for k in range(1, steps + 1):
        stored_sign = -1 if direct & 0x8000 else 1
        new = nearest(name, stored_sign * ticks(name, direct & 0x7FFF) - delta)
        require((new == direct) == predicted, "directional midpoint mismatch")
        stalls += int(new == direct)
        direct = new
        target = x - k * delta
        master = exact_master(target)
        digest.update(direct.to_bytes(2, "big"))
        digest.update(master.to_bytes(4, "big"))
    refreshed = nearest(name, target)
    if steps > 1:
        require(stalls == steps and refreshed != start, "stagnation proof failed")
    return dict(format=name, start=start, gradient=grad, eta=eta, steps=steps,
                delta_bits=cast, direct=direct, stalls=stalls, master=master,
                refreshed=refreshed, truth=str(Fraction(target, UNIT)),
                trace_sha256=digest.hexdigest())


def canonical(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()


def validate(line, answers):
    row = json.loads(line)
    if not isinstance(row, dict):
        raise ValueError("expected an object")
    key = tuple(row.get(k) for k in ("format", "start", "gradient", "eta", "steps"))
    require(key in answers, "unknown precision case")
    require(line == answers[key], "precision certificate mismatch")
    return key


def verify(lines, answers):
    seen = set()
    for line in lines:
        key = validate(line, answers)
        require(key not in seen, "duplicate precision case")
        seen.add(key)
    require(seen == answers.keys(), "missing precision case")


def mutations(lines, answers):
    count = 0
    for line in lines:
        row = json.loads(line)
        for field, old in row.items():
            changed = dict(row)
            if field == "trace_sha256":
                changed[field] = f"{int(old, 16) ^ 1:064x}"
            else:
                changed[field] = old ^ 1 if isinstance(old, int) else "0"
            try:
                validate(canonical(changed), answers)
            except ValueError:
                count += 1
            else:
                raise ValueError(f"accepted altered {field}")
    for damaged in (lines[1:], lines + lines[:1]):
        try:
            verify(damaged, answers)
        except ValueError:
            count += 1
        else:
            raise ValueError("accepted damaged coverage")
    return count


def main():
    require(len(sys.argv) <= 2, "expected at most one data file")
    path = (Path(sys.argv[1]) if len(sys.argv) == 2 else
            Path(__file__).resolve().parents[1] / "data" / "precision.jsonl")
    answers = {key: canonical(prove(*key)) for key in required_cases()}
    lines = path.read_bytes().splitlines(keepends=True)
    verify(lines, answers)
    killed = mutations(lines, answers)
    lengths = [key[-1] for key in answers if key[-1] > 1]
    probes = len(answers) - len(lengths)
    require(len(lengths) == 12 and probes == 120, "coverage regression")
    print(f"precision trajectories={len(lengths)} stalls={sum(lengths)}/{sum(lengths)} "
          f"master_errors=0 probes={probes} mutations_rejected={killed}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, TypeError) as error:
        sys.exit(f"precision check failed: {error}")
