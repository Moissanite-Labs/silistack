"""Round each multiply and add separately in two binary formats."""

from fractions import Fraction


def rounded(value, precision):
    """Finite round-to-nearest, ties to even. Both formats use 8 exponent bits."""
    if precision not in (8, 24):
        raise ValueError("unsupported precision")
    x = Fraction(value)
    if not x:
        return x
    exponent = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < Fraction(2) ** exponent:
        exponent -= 1
    step = Fraction(2) ** (max(-126, exponent) - precision + 1)
    result = round(x / step) * step
    if abs(result) >= 1 << 128:
        raise ValueError("overflow")
    return result


def _product(x, y, cast):
    def entry(row, col):
        acc = 0
        for a, b in zip(row, col, strict=True):
            acc = cast(acc + cast(cast(a) * cast(b)))
        return acc

    columns = list(zip(*y, strict=True))
    return [[entry(row, col) for col in columns] for row in x]


def _scores(h, wq, uk, cache, cast):
    def mm(x, y):
        return _product(x, y, cast)

    def transpose(x):
        return list(zip(*x, strict=True))

    direct = mm(mm(h, wq), transpose(mm(cache, uk)))
    absorbed = mm(mm(h, mm(wq, transpose(uk))), transpose(cache))
    return direct, absorbed


def _det(x):
    return x[0][0] * x[1][1] - x[0][1] * x[1][0]


def certify(inputs):
    if type(inputs) is not dict or set(inputs) != {"precision", "hidden", "wq", "uk", "cache"}:
        raise ValueError("invalid drift fields")
    p = inputs["precision"]
    if type(p) is not int or p not in (8, 24):
        raise ValueError("invalid precision")
    matrices = [inputs[k] for k in ("hidden", "wq", "uk", "cache")]
    for matrix in matrices:
        if type(matrix) is not list or len(matrix) != 2:
            raise ValueError("expected a pair of rows")
        for row in matrix:
            if type(row) is not list or len(row) != 2 or any(
                    type(x) is not int or rounded(x, p) != x for x in row):
                raise ValueError("expected exactly representable input pairs")
    exact, other = _scores(*matrices, Fraction)
    direct, fused = _scores(*matrices, lambda x: rounded(x, p))
    if (exact != other or not _det(exact) or not _det(direct)
            or _det(fused) or not any(map(any, fused))):
        raise ValueError("missing rank loss")

    def strings(matrix):
        return [list(map(str, row)) for row in matrix]

    return {"exact": strings(exact), "expanded": strings(direct), "absorbed": strings(fused),
            "determinants": [str(_det(x)) for x in (exact, direct, fused)],
            "max_gap": str(max(abs(a-b) for u, v in zip(direct, fused)
                               for a, b in zip(u, v)))}


def verify(record):
    if (type(record) is not dict or set(record) != {"kind", "name", "inputs", "claims"}
            or record["kind"] != "drift" or type(record["name"]) is not str
            or not record["name"] or certify(record["inputs"]) != record["claims"]):
        raise ValueError("incorrect rank witness")


def records():
    examples = []
    for p, name in ((24, "binary32"), (8, "bf16")):
        m = 1 << (p + 1)
        x = {"precision": p, "hidden": [[1, 1], [1, 0]], "wq": [[m, 1], [-m, 1]],
             "uk": [[1, 1], [1, 0]], "cache": [[1, 0], [0, 1]]}
        examples.append({"kind": "drift", "name": name, "inputs": x, "claims": certify(x)})
    return examples
