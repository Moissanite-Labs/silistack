"""Require independent agreement before accepting or regenerating the fixture."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from certs.stream import DATA, NATIVE, check_file, counts, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--write", action="store_true", help="regenerate the repository fixture")
    args = parser.parse_args()
    if args.path and args.write:
        parser.error("--write always uses the repository fixture")
    expected = generate()
    path = args.path or DATA
    if args.write:
        if subprocess.check_output([NATIVE, "--emit"]) != expected:
            raise ArithmeticError("C and Python streams differ, refusing to write")
        with tempfile.TemporaryDirectory(dir=DATA.parent) as folder:
            tmp = Path(folder) / DATA.name
            tmp.write_bytes(expected)
            tmp.replace(DATA)
    try:
        check_file(path, expected)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    subprocess.run([NATIVE, path.resolve()], check=True)
    by_kind = counts(expected)
    print(f"Python verified {sum(by_kind.values())} records {by_kind}")


if __name__ == "__main__":
    main()
