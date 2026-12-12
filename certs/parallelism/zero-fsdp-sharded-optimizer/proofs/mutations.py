"""Exercise the independent checkers without a manifest or byte comparison."""

from fractions import Fraction
import json


def reject(verify, target, data, label):
    target.write_bytes(data)
    try:
        verify(target)
    except ValueError:
        return
    raise RuntimeError(f"surviving mutation: {label}")


def changed(suite, value):
    if value is None:
        return 0
    if type(value) is int:
        return value + 1
    if suite == "rounding":
        return f"{int(value, 16) ^ 1:08x}"
    if value[0].isdigit():
        return str(Fraction(value) + 1)
    return value + "_altered"


def leaves(container):
    items = container.items() if isinstance(container, dict) else enumerate(container)
    for key, value in items:
        if isinstance(value, (dict, list)):
            yield from leaves(value)
        else:
            yield container, key, value


def corrupt(suite, data, verify, work):
    target = work / "damaged"
    if suite == "native":
        # Change each of the fifteen scaled outputs in the simultaneous tie row.
        first, second, rest = data.split(b"\n", 2)
        words = second.split()
        for index in range(12, 27):
            variant = words.copy()
            variant[index] = str(int(words[index]) ^ 1).encode()
            reject(verify, target, b"\n".join((first, b" ".join(variant), rest)), index)
        return 15
    obj = json.loads(data)
    count = 0
    for parent, key, value in leaves(obj):
        parent[key] = changed(suite, value)
        reject(verify, target, json.dumps(obj).encode(), (suite, key, value))
        parent[key] = value
        count += 1
    return count


# Each variant must still run and produce a distinct, parseable result.
EDITS = {
    "accounting": [
        ('"master": [4, 1]', '"master": [2, 1]'),
        ("left[0] - right[0]", "left[0] + right[0]"),
        ("ceiling * b", "ceiling * a"),
        ("[2 * k for k in legs]", "[k for k in legs]"),
        ("2 * (hosts - 1) * chunk", "2 * hosts * chunk"),
        ("3 * intra", "2 * intra"),
        ("flat = (-total) % grain", "flat = grain - total % grain"),
        ("saving // grain", "saving % grain"),
    ],
    "crossover": [
        ("(2, 1, M3 + U)", "(2, 0, M3 + U)"),
        ("(0, 2, M2 + U)", "(0, 2, M2)"),
        ("F(compute * BW, U) + offset", "F(compute * BW, U) - offset"),
        ("// boundary.denominator + 1", "// boundary.denominator"),
        ("ceil_ratio(F(S, capacity))", "S // capacity"),
        ("6 * length * width**2", "4 * length * width**2"),
        ("transfer = startup +", "transfer = 0 * startup +"),
    ],
    "rounding": [
        ("high % 2", "high % 2 == 0"),
        ("bit_length() - 24", "bit_length() - 23"),
        ("words[i:] + words[:i]", "words"),
        ("sum(map(abs, gradients))", "abs(sum(gradients))"),
        ("factorial(4) * 5", "factorial(4) * 4"),
    ],
    "native": [
        ("(16, 4, 2, 0)", "(16, 4, 4, 0)"),
        ("leg = p * (n - 1)", "leg = p * n"),
        ("k * denominator > numerator", "k * denominator >= numerator"),
        ("batch * overlap_scale >= rate", "batch * overlap_scale > rate"),
        ("sum(terms), sum(terms)", "sum(terms), sum(terms[:-1])"),
    ],
}


def alter(suite, producer, original, generate, verify, work):
    source = producer.read_text(encoding="utf-8")
    script = work / "variant.py"
    for before, after in EDITS[suite]:
        if source.count(before) != 1:
            raise RuntimeError(f"ambiguous edit: {before}")
        script.write_text(source.replace(before, after), encoding="utf-8")
        variant = generate(script)
        if variant == original:
            raise RuntimeError(f"ineffective edit: {before}")
        reject(verify, work / "altered", variant, before)
    return len(EDITS[suite])
