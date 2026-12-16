"""Negative controls for the two native input streams."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def word(blob, index):
    return struct.unpack_from("<I", blob, 4 * index)[0]


def replace(blob, index, value):
    changed = bytearray(blob)
    struct.pack_into("<I", changed, 4 * index, value)
    return bytes(changed)


def flip(blob, index, mask=1):
    return replace(blob, index, word(blob, index) ^ mask)


def small_inputs():
    # Keep a partial SIMD vector, both reciprocal witnesses and a trace prefix.
    batch = Path("build/batch.bin").read_bytes()
    n = min(17, word(batch, 1))
    batch = replace(batch[:8 + 20 * n] + batch[-56:], 1, n)
    history = Path("build/history.bin").read_bytes()
    steps = min(17, word(history, 5))
    history = replace(replace(history[:28 + 32 * steps], 1, 1), 5, steps)
    return batch, history


def bad_batch(data):
    yield "empty", b""
    yield "short header", data[:7]
    yield "magic", flip(data, 0)
    yield "no rows", replace(data[:8] + data[-56:], 1, 0)
    yield "too many rows", replace(data, 1, (1 << 20) + 1)
    yield "short row", data[:-57]
    yield "missing reciprocal", data[:-28]
    yield "short reciprocal", data[:-1]
    yield "extra byte", data + b"\0"
    yield "input sign", flip(data, 2, 1 << 31)
    tail = 2 + 5 * (word(data, 1) - 1)
    for i, policy in enumerate(("E4 non-sat", "E4 sat", "E5 non-sat", "E5 sat"), 1):
        yield policy + " code", flip(data, 2 + i)
        yield policy + " tail flag", flip(data, tail + i, 1 << 9)
    yield "reserved bit", flip(data, tail + 1, 1 << 31)
    fields = ("x", "s", "reciprocal", "quotient", "product", "division code", "product code")
    for fmt in range(2):
        start = tail + 5 + fmt * 7
        for offset, field in enumerate(fields):
            mask = 1 << 31 if offset < 2 else 1
            yield f"witness {fmt} {field}", flip(data, start + offset, mask)
        yield f"witness {fmt} zero divisor", replace(data, start + 1, 0)


def bad_history(data):
    yield "empty", b""
    yield "short header", data[:7]
    yield "magic", flip(data, 0)
    yield "no traces", replace(data[:8], 1, 0)
    yield "missing trace", replace(data, 1, 2)
    yield "short trace header", data[:27]
    yield "short sample", data[:-1]
    yield "extra byte", data + b"\0"
    yield "no samples", replace(data[:28], 5, 0)
    for index, name, value in (
        (2, "format", 2), (3, "margin", 13), (4, "empty ring", 0),
        (4, "oversized ring", 257), (5, "too many samples", 65537),
        (6, "zero seed", 0), (6, "oversized seed", (1 << 20) + 1),
        (7, "oversized amax", (1 << 20) + 1), (8, "above amax", word(data, 7) + 1),
        (9, "sign range", 2), (11, "zero numerator", 0), (12, "zero denominator", 0),
    ):
        yield name, replace(data, index, value)
    yield "sign disagreement", flip(data, 9)
    yield "wrong delayed peak", flip(data, 10)
    yield "unreduced scale", replace(replace(data, 11, 2 * word(data, 11)),
                                     12, 2 * word(data, 12))
    yield "saturation code", flip(data, 13)
    yield "non-saturating code", flip(data, 14)
    yield "last sample flag", flip(data, len(data) // 4 - 1, 1 << 10)


def check(binary, paths, name, status):
    result = subprocess.run([binary, *paths], capture_output=True, timeout=30)
    error = result.stderr.lower()
    if (result.returncode != status or (status and not error.strip())
            or b"sanitizer" in error or b"runtime error:" in error):
        raise RuntimeError(f"{binary} {name} returned {result.returncode}, "
                           f"expected {status}, stderr {result.stderr!r}")


def exercise(binary, paths, originals):
    for path, blob in zip(paths, originals):
        path.write_bytes(blob)
    check(binary, paths, "positive control", 0)
    count = 0
    for path, original, cases in zip(paths, originals, (bad_batch, bad_history)):
        for name, changed in cases(original):
            if changed == original:
                raise ValueError(f"unchanged fixture {name}")
            path.write_bytes(changed)
            check(binary, paths, f"{path.name} {name}", 1)
            count += 1
        path.write_bytes(original)
    print(f"{binary} rejected {count}/{count} invalid fixtures")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("supply at least one verifier executable")
    inputs = small_inputs()
    with tempfile.TemporaryDirectory() as directory:
        files = [Path(directory, name) for name in ("batch.bin", "history.bin")]
        for executable in sys.argv[1:]:
            exercise(executable, files, inputs)
