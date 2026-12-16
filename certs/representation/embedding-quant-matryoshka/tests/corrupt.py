"""Require independent, explicit rejection of each damaged certificate file."""

from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import records

CORPUS = ROOT / "data" / "certificates.txt"
CLAIMS = {b"E": 5, b"P": 5, b"B": 2, b"T": 5, b"A": 2, b"H": 5}


def encode(fields):
    return b" ".join(fields) + b"\n"


def decimal(value):
    return str(value).encode("ascii")


def replace(fields, index, value):
    changed = fields.copy()
    changed[index] = value
    return encode(changed)


def damaged(row):
    fields = row[:-1].split(b" ")
    tag = fields[0]
    claims = CLAIMS[tag]

    # Change every claimed scalar, including counts and intermediate energies.
    for offset in range(1, claims + 1):
        for delta in (-31, -7, -3, -2, -1, 1, 2, 3, 7, 31):
            yield "claim", replace(fields, -offset, decimal(int(fields[-offset]) + delta))

    # Probe both ends of the coordinate payload, before the claim fields.
    first = 3 if tag in (b"P", b"H") else 2
    stop = len(fields) - claims
    for index in (first, first + 1, stop - 2, stop - 1):
        if tag in (b"E", b"P", b"H"):
            bad = (-1001, 1001, -32768, 32767, 2**31)
        elif tag == b"A" and index < first + 2:
            bad = (-129, 128, 255, -256, 2**31)
        elif tag == b"T":
            bad = (-2, 2, -128, 127, 2**31)
        else:
            bad = (-2, 0, 2, 127, 2**31)
        for value in bad:
            yield "domain", replace(fields, index, decimal(value))
    for value in (-1, 0, 1001, 2**31):
        yield "domain", replace(fields, 1, decimal(value))
    if tag in (b"P", b"H"):
        for d in (-1, 0, 15, 17, 255, 257):
            yield "domain", replace(fields, 2, decimal(d))

    # Some spellings denote the original value in permissive number parsers.
    head = fields[1]
    for text in (
        b"+" + head, b"0" + head, head + b".0", head + b"e0", head + b"/1",
        b"-0", b"+", b"-", b"--1", b"1_0", b"0x10", b"NaN", b"inf",
        b"\xd9\xa1", b"\xe2\x88\x921", b"\xff", b"1\x00", b"9" * 5000,
        b"9223372036854775808", b"-9223372036854775809",
    ):
        yield "number", replace(fields, 1, text)
    for sep in (b"  ", b"\t", b"\v", b"\f", b"\r", b"\n", b"\x00", b",",
                b"\xc2\xa0", b"\x1f"):
        yield "syntax", row.replace(b" ", sep, 1)
    for text in (
        b" " + row, b"\xef\xbb\xbf" + row, row.lower(), row[:-1] + b"\r\n",
        row[:-1] + b" \n", row[:-1] + b" 0\n", row[:-1] + b"\x00\n",
        row[:-1] + b" 0" * 800 + b"\n", row + b"\n", row + b"\x00",
    ):
        yield "syntax", text

    for cut in (1, 2, 3, len(row) // 2, len(row) - 2, len(row) - 1):
        yield "truncated", row[:cut]
    for end in (first, stop - 1, stop, len(fields) - 1):
        yield "truncated", encode(fields[:end])
    for last in (row[:-1], row.lower(), row.replace(b" ", b"\t", 1),
                 replace(fields, 1, b"0"), replace(fields, -1, b"NaN"),
                 replace(fields, -1, decimal(int(fields[-1]) + 1))):
        yield "late", row + last


def forgeries(samples, rows):
    """Alter related fields together so a partial checker can see agreement."""
    inversion = next(row for row in rows if row.startswith(b"P 1 16 ")
                     and row.endswith(b" 1 1 4 -1 0\n"))
    prefix = inversion[:-1].split(b" ")[:-5]
    # Each alleged tail has (full - delta)^2 > qt * dt.
    for claims in ((1, 0, 4, -1, 1), (1, 1, 0, -1, 1),
                   (1, 0, 4, 2, 1), (1, 1, 3, -1, 0)):
        yield encode(prefix + list(map(decimal, claims)))

    fields = samples[b"B"][:-1].split(b" ")
    d, h = int(fields[1]), int(fields[-2])
    h += 1 if h < d else -1
    yield encode(fields[:-2] + [decimal(h), decimal(d - 2 * h)])

    fields = samples[b"T"][:-1].split(b" ")
    fields[-5] = decimal(int(fields[-5]) + 1)
    fields[-1] = decimal(int(fields[-1]) + 1)
    yield encode(fields)

    fields = samples[b"E"][:-1].split(b" ")
    yield encode(fields[:-5] + [decimal(int(v) + 1) for v in fields[-5:]])

    fields = samples[b"A"][:-1].split(b" ")
    false_bound = b"0" if int(fields[-1]) else b"1"
    yield encode(fields[:-2] + [false_bound, false_bound])

    # The equal zero vectors have consistent recomputed fields but cannot
    # witness distinct documents separated by rotation.
    fields = samples[b"H"][:-1].split(b" ")
    yield encode(fields[:3] + [b"0"] * (len(fields) - 3))


def campaign(rows):
    samples = {tag: max((r for r in rows if r.startswith(tag + b" ")), key=len)
               for tag in CLAIMS}
    yield "empty", b""
    for row in samples.values():
        yield from damaged(row)
    for row in forgeries(samples, rows):
        yield "forgery", row


def native(executable, path, count=0):
    result = subprocess.run([executable, path], capture_output=True, timeout=10)
    if count:
        expected = (0, decimal(count) + b"\n", b"")
    else:
        # A sanitizer failure can also exit 1. Require a clean rejection.
        diagnostic = (b"invalid certificate at line 1\n", b"invalid certificate at line 2\n",
                      b"empty certificate file\n")
        if result.stderr not in diagnostic:
            raise RuntimeError(f"unexpected native diagnostic {result.stderr[:500]!r}")
        expected = (1, b"", result.stderr)
    if (result.returncode, result.stdout, result.stderr) != expected:
        raise RuntimeError(f"unexpected native result {result!r}")


def main(executable):
    rows = CORPUS.read_bytes().splitlines(keepends=True)
    # A checker that rejects everything must fail before the campaign starts.
    if records.check_file(CORPUS) != len(rows):
        raise RuntimeError("wrong Python baseline count")
    native(executable, CORPUS, len(rows))
    totals = Counter()
    seen = set()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "bad.txt"
        for i, (kind, body) in enumerate(campaign(rows), 1):
            if body in seen:
                raise RuntimeError(f"duplicate corruption {i} ({kind})")
            seen.add(body)
            path.write_bytes(body)
            try:
                records.check_file(path)
            except ValueError:
                pass
            else:
                raise RuntimeError(f"Python accepted corruption {i} ({kind})")
            try:
                native(executable, path)
            except RuntimeError as exc:
                raise RuntimeError(f"corruption {i} ({kind})") from exc
            totals[kind] += 1
    if len(seen) < 600:
        raise RuntimeError("insufficient corruptions")
    print(f"corrupt files rejected by both readers {len(seen)}/{len(seen)}",
          " ".join(f"{k}={v}" for k, v in sorted(totals.items())))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: corrupt.py [VERIFIER]")
    if len(sys.argv) == 1 and not (ROOT / "build" / "verify").exists():
        subprocess.run(["make", "build/verify"], cwd=ROOT, check=True)
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "build" / "verify")
