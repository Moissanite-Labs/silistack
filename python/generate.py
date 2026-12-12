"""Write the deterministic v1 certificate stream to stdout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import bounds, encode, kernel, online, rotary


def main():
    for module in (online, rotary, bounds, kernel):
        for tag, *fields in module.records():
            sys.stdout.buffer.write(encode(tag, fields))


if __name__ == '__main__':
    main()
