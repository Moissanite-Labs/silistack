"""Check the committed certificates from any working directory."""

from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
COUNTS = {"edges": 16, "groups": 432, "matrices": 112, "power": 8}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dataset():
    names = {f"data/{stem}.jsonl" for stem in COUNTS}
    actual = {f"data/{p.name}" for p in (ROOT / "data").iterdir()}
    require(actual == names, "unexpected or missing data")
    manifest = []
    rows = {}
    for stem, count in COUNTS.items():
        name = f"data/{stem}.jsonl"
        payload = (ROOT / name).read_bytes()
        manifest.append(f"{sha256(payload).hexdigest()}  {name}\n")
        lines = payload.splitlines()
        require(len(lines) == len(set(lines)) == count, f"inventory in {name}")
        rows[stem] = list(map(json.loads, lines))
        for raw, row in zip(lines, rows[stem]):
            canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            require(canonical.encode("ascii") == raw, "noncanonical record")
    require((ROOT / "SHA256SUMS").read_bytes() == "".join(manifest).encode("ascii"),
            "checksum manifest")
    return rows


def corruptions(check, case):
    # Perturb each field in turn, bypassing the checksum layer.
    killed = 0
    for key in sorted(case.keys() - {"name"}):
        bad = deepcopy(case)
        ref, field = bad, key
        while isinstance(ref[field], list):
            ref, field = ref[field], 0
        value = ref[field]
        ref[field] = str(F(value) + 1) if type(value) is str else value + 1
        try:
            check(bad)
        except ValueError:
            killed += 1
        else:
            raise RuntimeError(f"surviving mutation in {key}")
    return killed


def main():
    if len(sys.argv) != 1 and (len(sys.argv) != 3 or sys.argv[1] != "--native"):
        raise SystemExit("usage: verify.py [--native export.jsonl]")
    core, edges, power = [runpy.run_path(str(ROOT / f"{name}.py"))
                          for name in ("core", "edges", "power")]
    rows = dataset()
    checks = {"matrices": core["verify_matrix"], "groups": core["verify_group"],
              "edges": edges["verify"], "power": power["verify"]}
    for stem, check in checks.items():
        for i, row in enumerate(rows[stem], 1):
            try:
                check(row)
            except Exception as exc:
                raise ValueError(f"invalid {stem} line {i}") from exc
    core["examples"](rows["matrices"])
    counts = dict(COUNTS)
    counts.update(core["sweep"]())
    killed = 0
    for name, module in (("power", power), ("edges", edges)):
        counts.update(module["sweep"](rows[name]))
        killed += module["mutations"](rows[name])
    killed += corruptions(checks["matrices"], rows["matrices"][3])
    killed += corruptions(checks["groups"], rows["groups"][1])
    if len(sys.argv) == 3:
        records = Path(sys.argv[2]).read_bytes().splitlines()
        require(len(records) == 256, "native export length")
        for row in map(json.loads, records):
            core["verify_native"](row)
        counts["native_pairs"] = len(records)
    counts["python_corruptions_rejected"] = killed
    print("PASS", " ".join(f"{key}={value}" for key, value in counts.items()))


if __name__ == "__main__":
    main()
