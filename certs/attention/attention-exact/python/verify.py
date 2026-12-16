"""Parse and verify a canonical attention certificate stream."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounds
import kernel
import online
import rotary

DOMAIN = b"attention-exact-certs/v1\n"
SEQUENCE = 'A'*13 + 'T'*13 + 'X'*3 + 'R'*10 + 'E'*23 + 'K'*6
LIMIT = 45056
EXPECTED = "8b0a82d6656566e093683556efeda24eb375b8ef4d8977d664bcae7b80de5825"


def encode(tag, fields):
    if not (1 <= len(fields) <= 2048 and all(
            type(x) is int and -(1 << 63) <= x < 1 << 63 for x in fields)):
        raise ValueError("expected signed 64-bit integers")
    return (tag + ' ' + ' '.join(map(str, fields)) + '\n').encode('ascii')


def parse(line):
    if len(line) > LIMIT or not line.endswith(b'\n'):
        raise ValueError("record framing")
    tag, *nums = line[:-1].split(b' ')
    if len(tag) != 1 or tag not in b'ATXREK' or any(len(x) > 20 for x in nums):
        raise ValueError("tag or integer width")
    tag = tag.decode('ascii')
    fields = tuple(map(int, nums))
    if line != encode(tag, fields):
        raise ValueError("noncanonical encoding")
    return tag, fields


def validate(stream, corpus=True):
    digest = sha256(DOMAIN)
    total = 0
    while line := stream.readline(LIMIT + 1):
        tag, fields = parse(line)
        if corpus and SEQUENCE[total:total+1] != tag:
            raise ValueError("unexpected record")
        if tag in 'ATX':
            online.verify(tag, fields)
        elif tag == 'R':
            rotary.verify(fields)
        elif tag == 'E':
            bounds.verify(fields)
        elif tag == 'K':
            kernel.verify(fields)
        digest.update(b'ok ' + line)
        total += 1
    if total == 0 or (corpus and total != len(SEQUENCE)):
        raise ValueError("incomplete corpus")
    if corpus and digest.hexdigest() != EXPECTED:
        raise ValueError("corpus digest")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--records', action='store_true', help='allow any nonempty sequence')
    args = parser.parse_args()
    try:
        with args.path.open('rb') as stream:
            print(validate(stream, not args.records))
    except (OSError, ValueError) as exc:
        print(f'rejected: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
