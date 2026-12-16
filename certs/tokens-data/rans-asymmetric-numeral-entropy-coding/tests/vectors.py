"""Export complete frames and each Python state transition for native replay."""

from bisect import bisect_right
from hashlib import shake_256
from pathlib import Path
from struct import pack, unpack
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rans import Table, compress, decompress
from verify import load, verify

COUNT = 2048


def samples(frames):
    # First block is the timed workload. Match the histogram exactly.
    model = Table((97, 61, 44, 27, 13, 9, 4, 1))
    order = list(range(65536))
    words = unpack("<65536H", shake_256(b"mixed").digest(2 * len(order)))
    for i in reversed(range(1, len(order))):
        j = words[i] % (i + 1)
        order[i], order[j] = order[j], order[i]
    yield model, 8, [bisect_right(model.c, x % 256)-1 for x in order]

    for filename, frame in sorted(frames.items()):
        name, bits, lanes = filename.removesuffix(".rans").split("-")
        if lanes == "16":
            f = {"comparison": (15, 1), "ternary": (62, 1, 1)}.get(name, (31, 1))
            model = Table(f)
            yield model, int(bits), decompress(model, frame, int(bits), 16)

    # Zero shift, full-width frequency and the highest possible symbol.
    for bits in (8, 16):
        yield Table([1]), bits, [0] * (16 * bits)
        yield Table([65536]), bits, [0] * (16 * (bits + 1))
        yield Table([1] * 65536), bits, list(range(65536))

    # One timed block, eight stored interleaved blocks and six limit cases.
    for i in range(COUNT - 1 - 8 - 6):
        bits = 8 if i % 2 == 0 else 16
        m = (i // 2) % 16 + 1
        total = 1 << m
        # Alternate skewed, varied and nearly uniform partitions.
        k = min(total, 2 + (i * 13) % 31)
        q, r = divmod(total, k)
        if (i // 32) % 3 == 0:
            f = [total - 1, 1]
        elif (i // 32) % 3 == 1:
            f = [q + int(j < r) for j in range(k)]
        else:
            cuts = unpack(f"<{k}H", shake_256(pack("<I", i)).digest(2*k))
            edges = sorted({0, total, *(v % total for v in cuts)})
            f = [b-a for a, b in zip(edges, edges[1:])]
            if len(f) == 1:
                f = [1, total - 1]
        count = 16 * (3 + i % 61)
        values = unpack(f"<{count}H", shake_256(pack("<Q", i)).digest(2*count))
        yield Table(f), bits, [v % len(f) for v in values]


def main(path):
    cert, frames = load()
    verify(cert, frames)
    directory = path.parent / "frames"
    directory.mkdir(exist_ok=True)
    for name, frame in frames.items():
        (directory / name).write_bytes(frame)
    distinct = set()
    symbols = 0
    with path.open("wb") as out:
        out.write(b"RANS16V1" + pack("<I", COUNT))
        for model, bits, source in samples(frames):
            n = len(source)
            trace = [None] * n
            frame = compress(model, source, bits, 16, trace)
            if decompress(model, frame, bits, 16) != source or n % 16:
                raise ValueError("invalid Python oracle")
            distinct.add(frame)
            symbols += n
            out.write(pack("<III", model.total.bit_length()-1, bits, len(model.f)))
            out.write(pack(f"<{len(model.f)}I", *model.f))
            out.write(frame)
            out.write(pack(f"<{n}I", *source))
            out.write(pack(f"<{2*n}I", *(value for pair in trace for value in pair)))
    if len(distinct) != COUNT:
        raise ValueError("missing or duplicate interleaved streams")
    print(f"Oracle produced {COUNT} distinct frames with {symbols} symbol transitions")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
