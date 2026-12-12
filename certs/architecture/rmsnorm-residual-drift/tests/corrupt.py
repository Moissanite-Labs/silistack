"""Change each scalar leaf, then challenge schema, framing and archive order."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import archive


def edits(value):
    """One distinct, type-preserving scalar substitution per leaf."""
    if isinstance(value, dict):
        for key, sub in value.items():
            for changed in edits(sub):
                yield {**value, key: changed}
    elif isinstance(value, list):
        for i, sub in enumerate(value):
            for changed in edits(sub):
                yield value[:i] + [changed] + value[i + 1:]
    elif type(value) is int:
        yield value + 1
    elif isinstance(value, str):
        try:
            number = Fraction(value)
        except (ValueError, ZeroDivisionError):
            yield value + "!"
        else:
            yield str(number + 1)
    else:
        raise TypeError(type(value))


def attacks(lines):
    for i, raw in enumerate(lines):
        row = json.loads(raw)
        prefix, suffix = b"".join(lines[:i]), b"".join(lines[i+1:])
        for edit in edits(row):
            yield "leaf", prefix + archive.encode(edit) + suffix
        for key in row:
            missing = row.copy()
            del missing[key]
            yield "missing", prefix + archive.encode(missing) + suffix
        for replacement in (
            b"", raw + raw, raw[:-1], raw[:-1] + b"\r\n",
            b'{"id":"duplicate",' + raw[1:], b'{"x":NaN,' + raw[1:],
            archive.encode(dict(row, kind=True)), archive.encode(dict(row, note=None)),
            b"\xff" + raw, b"[ " * 1024 + raw,
        ):
            yield "framing", prefix + replacement + suffix
    yield "order", b"".join(reversed(lines))
    yield "order", b"".join(lines[1:] + lines[:1])
    yield "framing", b"".join(lines) + b"\x00"
    yield "framing", b"".join(lines).replace(b'"5"', b'"10/2"', 1)
    yield "framing", b"".join(lines).replace(b'"depth":1,', b'"depth":true,', 1)


def main():
    expected = archive.reference()
    original = archive.DATA.read_bytes()
    archive.verify(BytesIO(original), expected)
    counts, seen = Counter(), set()
    for family, payload in attacks(original.splitlines(keepends=True)):
        digest = sha256(payload).digest()
        if digest in seen or payload == original:
            raise RuntimeError("duplicate or ineffective attack")
        seen.add(digest)
        try:
            archive.verify(BytesIO(payload), expected)
        except ValueError:
            counts[family] += 1
        else:
            raise RuntimeError(f"accepted corruption in {family}")
    if len(seen) < 500:
        raise RuntimeError("insufficient corruptions")
    detail = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"corruptions={len(seen)} rejected={sum(counts.values())} {detail}")


if __name__ == "__main__":
    main()
