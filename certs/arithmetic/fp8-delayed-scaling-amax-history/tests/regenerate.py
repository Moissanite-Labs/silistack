"""Build transient native inputs, or explicitly replace the text certificates."""
from pathlib import Path
import runpy
import sys


def main():
    oracle = runpy.run_path("oracle.py")
    tables = {}
    generated = dict(oracle["certificates"](tables))
    if sys.argv[1:] == ["--fixtures"]:
        oracle["compare"](".", generated.items())
        for name, data in tables.items():
            Path("build", name).write_bytes(data)
    elif len(sys.argv) == 1:
        Path("certificates").mkdir(exist_ok=True)
        for name, data in generated.items():
            Path(name).write_bytes(data)
    else:
        raise SystemExit("expected --fixtures or no arguments")


if __name__ == "__main__":
    main()
