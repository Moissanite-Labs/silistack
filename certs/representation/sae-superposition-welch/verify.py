"""Verify stored certificates, corrupt each field and optionally cross-check C."""

import argparse
import json
import runpy
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "frames": {"frame": 13, "conference": 1, "obstruction": 5, "gerzon": 5},
    "recovery": {"recovery": 6, "pursuit": 3, "threshold": 3, "collision": 2,
                 "shrinkage": 2, "binary32": 2},
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def change(value):
    if type(value) is list:
        return [change(value[0])] + value[1:]
    if type(value) is bool:
        return not value
    if type(value) is int:
        return value + 1
    return str(Fraction(value) + 1)


def mutants(row):
    # Exercise each mathematical field independently of the file hashes.
    special = {"name": "", "kind": "unknown", "reason": "unknown", "m": row.get("d"),
               "w": None, "tau": "0", "index": -1}
    if "w" in row:
        w = row["w"]
        special["w"] = [["1234567", *w[0][1:]], *w[1:]]
    for key, value in row.items():
        new = special[key] if key in special else change(value)
        yield key, {**row, key: new}
    yield "extra", {**row, "extra": 0}
    if "c" in row:
        yield "noncanonical", {**row, "c": "+" + row["c"]}
    if "d" in row:
        yield "boolean", {**row, "d": True}
    if "z" in row:
        yield "missing", {k: v for k, v in row.items() if k != "corr"}


def verify_files():
    names = set()
    mutations = supports = 0
    attainment = set()
    paired = {}
    for group, counts in EXPECTED.items():
        validate = runpy.run_path(str(ROOT / (group + ".py")))["verify"]
        observed = Counter()
        for line in (ROOT / "data" / (group + ".jsonl")).read_bytes().splitlines():
            row = json.loads(line, object_pairs_hook=unique)
            validate(row)
            name = row["name"]
            check(name not in names, f"duplicate name {name}")
            names.add(name)
            if name in ("separated-omp", "inseparable-scores"):
                paired[row["kind"]] = (row["w"], row["z"])
            observed[row["kind"]] += 1
            supports += row.get("supports", 0)
            if row["kind"] == "frame":
                attainment.add((row["tight"], row["equiangular"]))
            for field, damaged in mutants(row):
                try:
                    validate(damaged)
                except ValueError:
                    mutations += 1
                else:
                    raise ValueError(f"{name} accepted corruption of {field}")
        check(observed == counts, f"{group} coverage")
    check(set(paired) == {"pursuit", "threshold"} and paired["pursuit"] == paired["threshold"],
          "missing joint example of OMP success and threshold failure")
    check(len(attainment) == 4, "missing equality or strict example")
    print(f"exact cases={len(names)} supports={supports} mutations_rejected={mutations}")


def apply(matrix, vector):
    return [sum(a*b for a, b in zip(v, vector, strict=True)) for v in matrix]


def native_case(case):
    """Use unbounded integer arithmetic and Gz instead of the encoder loop."""
    w, z = case["w"], case["z"]
    d, m = len(w), len(z)
    c, tau, lam = (case[key] for key in ("c", "tau", "lam"))
    cols = list(zip(*w, strict=True))
    check(1 <= d <= 32 and d < m == len(cols) <= 64 and c > 0, "native dimensions")
    check(all(abs(x) <= 8 for v in cols for x in v) and 0 <= min(z) <= max(z) <= 64
          and 0 <= tau <= 2**24 and 1 <= lam <= 2**17, "native domain")
    gram = [apply(cols, col) for col in cols]
    check(all(g[i] == c for i, g in enumerate(gram)), "unequal norms")
    peak = max(abs(x) for i, g in enumerate(gram) for j, x in enumerate(g) if i != j)
    slack = d * sum(x*x for g in gram for x in g) - (m*c)**2
    check(slack >= 0 and d*(m-1)*peak**2 >= (m-d)*c*c, "native Welch")
    corr = apply(gram, z)
    jump = [int(x > tau) for x in corr]
    match = int(jump == [int(x > 0) for x in z])
    p = [max(0, c*x - lam) for x in z]
    dual = apply(gram, [min(c*x, lam) for x in z])
    kkt = int(all(y == c*lam if t else abs(y) <= c*lam for t, y in zip(p, dual)))
    expected = dict(w=w, z=z, tau=tau, lam=lam, c=c, gram=gram, peak=peak, slack=slack,
                    welch=1, corr=corr, jump=jump, recovered=match, p=p, x=apply(w, z),
                    dual=dual, kkt=kkt)
    check(all_ints(case) and expected == case, "native arithmetic or schema mismatch")
    return d, m


def all_ints(value):
    if type(value) is dict:
        return all(map(all_ints, value.values()))
    if type(value) is list:
        return all(map(all_ints, value))
    return type(value) is int


def verify_native(path):
    raw = subprocess.check_output([str(path.resolve()), "--dump"])
    cases = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    sizes = Counter(map(native_case, cases))
    check(sizes == {(2, 3): 8, (3, 4): 8, (6, 16): 8, (16, 32): 8, (32, 64): 8},
          "native batch coverage")
    for key in ("recovered", "kkt"):
        check({case[key] for case in cases} == {0, 1}, f"missing native {key} control")
    print(f"independent integer cross-check cases={len(cases)} mismatches=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="path to the compiled verifier")
    args = parser.parse_args()
    verify_files()
    if args.native:
        verify_native(args.native)
