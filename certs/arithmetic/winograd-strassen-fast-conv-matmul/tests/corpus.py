"""Make independent integer answers for every lane of the native test batches."""

from array import array
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proofs"))
from codec import ROOT, parse
from strassen import multiply


COUNT = 8192


def cases(rows, cols):
    # All basis pairs, including terms with zero coefficient in *every* output.
    for u in range(rows):
        for v in range(cols):
            yield [int(i == u) for i in range(rows)], [int(j == v) for j in range(cols)]
    for x in (-127, 0, 127):
        for y in (-127, 0, 127):
            yield [x] * rows, [y] * cols
    yield [127 * (-1)**i for i in range(rows)], [127 * (-1)**j for j in range(cols)]
    state = 0x4C341E27 ^ (rows << 16) ^ cols
    for _ in range(COUNT - rows*cols - 10):
        sample = []
        for _ in range(rows + cols):
            state ^= (state << 13) & 0xffffffff
            state ^= state >> 17
            state ^= (state << 5) & 0xffffffff
            sample.append(state % 255 - 127)
        yield sample[:rows], sample[rows:]


def flatten(matrix):
    return [x for row in matrix for x in row]


def square(x, n):
    return [x[i:i+n] for i in range(0, n*n, n)]


def apply(matrix, x):
    return [sum(a*b for a, b in zip(row, x, strict=True)) for row in matrix]


def both_axes(matrix, tile):
    # Columns first, then apply the same matrix to each resulting row.
    columns = [apply(matrix, column) for column in zip(*tile)]
    return [apply(matrix, row) for row in zip(*columns)]


def normalise(values, scale):
    result = []
    for value in values:
        quotient, remainder = divmod(value, scale)
        if remainder:
            raise ValueError("non-integral scaled result")
        result.append(quotient)
    return result


def filtering(tile):
    at, bt = tile["AT"], tile["BT"]
    g = [[int(2*x) for x in row] for row in tile["G"]]
    if any(x != 2*y for u, v in zip(g, tile["G"]) for x, y in zip(u, v)):
        raise ValueError("non-integral filter map")

    def one(a, b):
        p = [x*y for x, y in zip(apply(bt, a), apply(g, b))]
        return normalise(apply(at, p), 2)

    def two(a, b):
        d = both_axes(bt, square(a, 4))
        f = both_axes(g, square(b, 3))
        p = [[x*y for x, y in zip(u, v)] for u, v in zip(d, f)]
        return normalise(flatten(both_axes(at, p)), 4)

    return one, two


def write_batch(stream, rows, cols, oracle):
    batch = [(a, b, oracle(a, b)) for a, b in cases(rows, cols)]
    if len(batch) != COUNT:
        raise ValueError("incomplete test set")
    for field in zip(*batch):
        array("i", flatten(zip(*field, strict=True))).tofile(stream)


def main():
    if array("i").itemsize != 4:
        raise RuntimeError("requires 32-bit int")
    certs = ROOT / "certificates"
    one, two = filtering(parse((certs / "winograd.json").read_bytes())["tiles"][0])
    scheme = parse((certs / "strassen.json").read_bytes())["scheme"]

    def product(a, b):
        result, _, _ = multiply(square(a, 4), square(b, 4), scheme, 1)
        return flatten(result)

    path = ROOT / "build" / "corpus.bin"
    path.parent.mkdir(exist_ok=True)
    with path.open("wb") as stream:
        array("i", [COUNT]).tofile(stream)
        write_batch(stream, 4, 3, one)
        write_batch(stream, 16, 9, two)
        write_batch(stream, 16, 16, product)
    print(f"Exact integer oracle: {COUNT} cases per operation")


if __name__ == "__main__":
    main()
