"""Replay the bundled certificates or check an external JSON Lines file."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.replay import Replay
from src.verify import verify_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=ROOT / "data" / "certificates.jsonl")
    parser.add_argument("--python-only", action="store_true", help="skip the C cross-checks")
    args = parser.parse_args()
    try:
        native = None if args.python_only else Replay()
        with args.file.open("rb") as stream:
            counts = verify_stream(stream, native)
    except (ValueError, OSError, ArithmeticError) as exc:
        raise SystemExit(f"verification failed: {exc}") from exc
    print(f"Verified {sum(counts.values())} records")
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if native:
        print("C11 replay and", ", ".join(native.blocks.paths.values()))


if __name__ == "__main__":
    main()
