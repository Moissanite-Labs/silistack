"""Fault injection below the checksum layer and against the file reader."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verify


def reject(function, *args):
    try:
        function(*args)
    except ValueError:
        return 1
    raise RuntimeError(f"corruption survived {function.__name__} {args!r}")


def corrupt(value, binary):
    """Change a single numeric entry, preserving the representation and shape."""
    if type(value) is list:
        return [corrupt(value[0], binary)] + value[1:]
    if type(value) is int:
        return value + 1
    if binary:
        return f"{int(value, 16) ^ 1:08x}"
    return str(Fraction(value) + 1009)


def perturbations(name, row):
    # Target every window and every EMA prefix, including nonterminal steps.
    for key, value in row.items():
        if key == "windows":
            for index, window in enumerate(value):
                for field, part in window.items():
                    changed = deepcopy(row)
                    changed[key][index][field] = corrupt(part, False)
                    yield changed
        elif name == "moments" and key in ("gradients", "full", "reduced"):
            for index, part in enumerate(value):
                changed = deepcopy(row)
                changed[key][index] = corrupt(part, False)
                yield changed
        else:
            yield {**row, key: corrupt(value, name == "drift")}


def algebra_faults(data):
    """Preserve some equations while breaking another, with valid shapes."""
    # Same span, same lift, different signed reduced coordinates.
    signed = deepcopy(data["projection"][0])
    signed["U"] = [["1"]]
    yield "projection", signed

    # Mistake equality in a tied eigenspace for a positive penalty.
    tied = data["truncation"][1]
    yield "truncation", dict(tied, excess="1/1000000000")

    # Repeat a legitimate leading update with consistent cumulative sum.
    # No subspace switch occurs and the path cannot reach full rank.
    example = data["trajectory"][0]
    window = example["windows"][0]
    twice = [[str(2*Fraction(x)) for x in row] for row in window["delta"]]
    yield "trajectory", dict(example, windows=[window, window], cumulative=twice)

    # Reverse the singular order but retain the exact projective update.
    reordered = deepcopy(example)
    first = reordered["windows"][0]
    first["G"] = [["41/25", "12/25"], ["12/25", "34/25"]]
    yield "trajectory", reordered

    # Count the two state arrays but omit the cached basis.
    for row in data["memory"]:
        if row["m"] != row["n"] and row["ratio"] == "1":
            cost = 2 * max(row["m"], row["n"]) * row["r"]
            yield "memory", dict(row, projected=str(cost), ratio=str(Fraction(cost, int(row["full"]))))

    for row in data["moments"]:
        defect = [["0"] * row["n"] for _ in range(row["m"])]
        yield "moments", dict(row, defect=defect)
    for row in data["stagnation"]:
        yield "stagnation", dict(row, fresh=row["P"])
        yield "stagnation", dict(row, loss="0")

    # Keep the rounded inputs but report the exact energy at the output.
    for row in data["drift"]:
        yield "drift", dict(row, energy_bits=[row["energy_bits"][0]] * 2)


def test_reader():
    with TemporaryDirectory() as path:
        root = Path(path)
        shutil.copytree(ROOT / "data", root / "data")
        sums = root / "SHA256SUMS"
        shutil.copyfile(ROOT / "SHA256SUMS", sums)
        verify.load(root)
        target = root / "data" / "memory.jsonl"
        blob = target.read_bytes()
        target.write_bytes(blob.replace(b'"m":1,', b'"m":2,', 1))
        count = reject(verify.load, root)
        target.write_bytes(blob[:-1])
        count += reject(verify.load, root)
        target.write_bytes(blob)
        sums.write_bytes(sums.read_bytes()[1:])
        count += reject(verify.load, root)
    for wrong in ('{"x":0,"x":0}', '{"x":1.00}', '{"x":NaN}', '{'):
        count += reject(verify.parse, wrong)
    return count


def main():
    data = verify.load(ROOT)
    verify.validate(data)
    values = schemas = 0
    for name, rows in data.items():
        for row in rows:
            for key in row:
                incomplete = row.copy()
                del incomplete[key]
                schemas += reject(verify.check, name, incomplete)
            schemas += reject(verify.check, name, dict(row, extra=1))
            for changed in perturbations(name, row):
                values += reject(verify.check, name, changed)

    sample = data["projection"][0]
    for bad in (dict(sample, m=True), dict(sample, r=0), dict(sample, G=[[]]),
                dict(sample, kept="00"), dict(sample, total=0.0)):
        schemas += reject(verify.check, "projection", bad)
    algebra = sum(reject(verify.check, name, bad) for name, bad in algebra_faults(data))
    reader = test_reader()
    print(f"PASS mutations rejected={values+schemas+reader+algebra} values={values}",
          f"schema={schemas} algebra={algebra} reader={reader}")


if __name__ == "__main__":
    main()
