"""Generate or verify the fixed, canonical set of certificate records."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernel import kernel, kernel_bench
from scan import affine, ssd
from stability import euler, hippo, lti, tustin

HEADER = b"SSM-SCAN-CERTS 1\n"
LENGTHS = (8, 16, 32, 64)
SHAPES = [(length, d) for length in (256, 1024, 4096, 16384) for d in (64, 128)]
SEED = 17


def cases():
    for n in (2, 4, 6, 8):
        yield hippo, (n,)
        for num, den in ((1, 4), (1, 2), (1, 1), (2, 1), (10, 1)):
            yield tustin, (n, num, den)
    yield euler, (6, 64)
    for length in LENGTHS:
        for kind in range(3):
            yield lti, (length, kind)
        for dense in range(2):
            for block in (3, 4, 7, 8, 16):
                yield affine, (length, dense, block, SEED)
        for power in range(length.bit_length()):
            yield ssd, (length, 1 << power, SEED)
    for shape in SHAPES:
        yield kernel, (*shape, SEED)


def transcript():
    yield HEADER
    for check, params in cases():
        witness = check(*params)
        label = check.__name__.upper()
        fields = " ".join(map(str, params))
        yield f"{label} {fields} {witness.numerator}/{witness.denominator} 0\n".encode("ascii")


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for number, expected in enumerate(transcript(), 1):
            if source.readline(192) != expected:
                raise ValueError(f"certificate mismatch at line {number}")
            digest.update(expected)
        if source.read(1):
            raise ValueError("trailing certificate data")
    return digest.hexdigest()


def main(args):
    if args == ["--benchmark"]:
        for shape in SHAPES:
            kernel_bench(*shape, SEED)
    elif len(args) == 2 and args[0] == "--generate":
        # Finish every check before replacing an existing corpus.
        payload = b"".join(transcript())
        Path(args[1]).write_bytes(payload)
        print(hashlib.sha256(payload).hexdigest())
    elif len(args) == 1:
        print(verify(Path(args[0])))
    else:
        raise ValueError("usage: verify.py FILE | --generate FILE | --benchmark")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError) as exc:
        sys.exit(f"verification failed: {exc}")
