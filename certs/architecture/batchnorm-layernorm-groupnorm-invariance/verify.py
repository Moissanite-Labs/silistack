"""Read the committed evidence directly and check its mathematical content."""

from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parent
archive = run_path(str(ROOT / "proofs/archive.py"))


def main():
    totals = {"theorems": 0, "counterexamples": 0}
    for name, domain in archive["modules"]():
        path = ROOT / "certificates" / f"{name}.json"
        data = archive["decode"](path.read_bytes())
        domain["verify"](data)
        for section in totals:
            totals[section] += len(data[section])
    print("Verified", " and ".join(f"{n} {key}" for key, n in totals.items()))


if __name__ == "__main__":
    main()
