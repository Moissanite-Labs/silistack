"""Reject corrupt binary witnesses in both builds, including at the two tails."""

from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory


MATCH_ROWS, SCORE_ROWS = 65551, 4099
INVALID = "invalid corpus\n"


def check(path, case, error):
    for build in ("opt", "san"):
        result = subprocess.run([f"build/{build}/verify", path],
                                capture_output=True, text=True, timeout=15)
        if (result.returncode != int(bool(error)) or result.stderr != error
                or (not error and result.stdout.count("differing_bits=0") != 3)):
            raise RuntimeError(f"{build} {case}: exit {result.returncode}, "
                               f"stdout={result.stdout!r}, stderr={result.stderr!r}")


def changes(data, scores, matching):
    """Word offsets count from the start of the file, including the magic."""
    def flip(index, bit=1):
        return struct.unpack_from("<I", data, 4 * index)[0] ^ bit

    yield 0, 0, INVALID
    # The reversal has 17 words. The following count and first complete
    # cascade occupy 40 words (five tokens, then two layers with r=2,1).
    for index in range(2, 19 + 40):
        yield index, flip(index), INVALID
    for index, bad in ((2, 7), (7, 65), (20, 0), (20, 13), (21, 0),
                       (21, 7), (22, 6), (23, 6)):
        yield index, bad, INVALID

    for col in range(4):
        yield scores + col*SCORE_ROWS, 7, INVALID
        yield scores + (col+1)*SCORE_ROWS - 1, 65, INVALID

    # Row 1 has four active (0,1) vectors. Row 0 has three active vectors
    # and requires a zero fourth slot, including both coordinates.
    for col in range(8):
        yield matching + col*MATCH_ROWS + 1, 11, INVALID
    for col in (1, 3, 5, 7):
        yield matching + col*MATCH_ROWS + 1, 0, INVALID
    for col in (6, 7):
        yield matching + col*MATCH_ROWS, 1, INVALID
    for col in range(8, 12):
        for bad in (0, 5):
            yield matching + col*MATCH_ROWS + 1, bad, INVALID
    for row in (0, 1):
        yield matching + 12*MATCH_ROWS + row, 2 + row, INVALID
    for col in (13, 14):
        for bad in (0, 9):
            yield matching + col*MATCH_ROWS, bad, INVALID

    # Demand the precise XOR mask for every output column on both boundaries.
    for start, height, columns in ((scores, SCORE_ROWS, range(4, 8)),
                                   (matching, MATCH_ROWS, range(15, 44))):
        for col in columns:
            for row in (0, height - 1):
                index = start + col*height + row
                bit = 1 << ((2*col + bool(row)) % 32)
                a, b = (bit, 0) if start == matching else (0, bit)
                error = f"scalar mismatch: match={a:08x} score={b:08x}\n"
                yield index, flip(index, bit), error


def run():
    data = Path("build/corpus.bin").read_bytes()
    matching = len(data) // 4 - MATCH_ROWS * 44
    scores = matching - SCORE_ROWS * 8
    count = 0
    with TemporaryDirectory(dir="build") as directory:
        path = Path(directory) / "fixture.bin"
        with path.open("wb", buffering=0) as out:
            out.write(data)
            check(path, "baseline", "")
            for index, bad, error in changes(data, scores, matching):
                out.seek(4 * index)
                out.write(struct.pack("<I", bad))
                check(path, f"word {index} set to {bad}", error)
                count += 1
                out.seek(4 * index)
                out.write(data[4*index:4*index+4])
            out.seek(len(data))
            out.write(b"\0")
            check(path, "trailing byte", INVALID)
            count += 1
            for length in (len(data) - 1, 4*matching - 1, 4*scores - 1, 75, 7, 0):
                out.truncate(length)
                check(path, f"truncated to {length} bytes", INVALID)
                count += 1
    print(f"Invalid native fixtures rejected per build (opt, san): {count}/{count}")


if __name__ == "__main__":
    run()
