"""Check the sealed evidence with an independent oracle for each domain."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
DOMAINS = ("banding", "geometry", "minhash")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_sources():
    for path in (ROOT / "proofs").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assert):
                raise ValueError(f"removable check in {path.name}")
            if (isinstance(node, ast.Constant) and type(node.value) in (float, complex)
                    or isinstance(node, ast.Name) and node.id in ("float", "complex")):
                raise ValueError(f"inexact arithmetic in {path.name}")


def forbid_number(text):
    raise ValueError(f"non-integer JSON number {text}")


def check_scalars(value):
    if type(value) is dict:
        for child in value.values():
            check_scalars(child)
    elif type(value) is list:
        for child in value:
            check_scalars(child)
    else:
        require(type(value) in (str, int), "non-exact scalar")


def parse(raw):
    obj = json.loads(raw.decode("ascii"), parse_float=forbid_number, parse_constant=forbid_number)
    require(type(obj) is dict, "expected an object")
    check_scalars(obj)
    # Excludes duplicate keys, alternate number spellings and line endings.
    canonical = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    require(raw == canonical.encode("ascii"), "non-canonical certificate")
    return obj


def read_certificates():
    names = [f"certificates/{name}.json" for name in DOMAINS]
    inventory = {path.relative_to(ROOT).as_posix() for path in (ROOT / "certificates").iterdir()}
    require(inventory == set(names), "certificate inventory")
    expected = []
    data = {}
    for domain, name in zip(DOMAINS, names, strict=True):
        raw = (ROOT / name).read_bytes()
        expected.append(sha256(raw).hexdigest() + "  " + name + "\n")
        data[domain] = parse(raw)
    require((ROOT / "SHA256SUMS").read_bytes() == "".join(expected).encode("ascii"),
            "incorrect SHA256SUMS")
    return data


def summary(data):
    tables = data["minhash"]["universes"].values()
    pairs = sum(len(t["hits"])**2 for t in tables)
    orders = sum(t["permutations"] for t in tables)
    trials = sum(t["permutations"] * len(t["hits"])**2 for t in tables)
    moments = data["minhash"]["moments"]
    variances = sum(len(m["variance"]) for m in moments.values())
    require((pairs, orders, trials, len(moments), variances) ==
            (21343, 5913, 84268873, 19, 190), "MinHash coverage")
    print(f"MinHash: {pairs} pairs, {orders} permutations, {trials} comparisons, "
          f"{len(moments)} Jaccard classes, {variances} binomial variances, 2 affine witnesses")

    geometry = data["geometry"]
    profiles = [p for family in ("polygons", "orbits")
                for g in geometry[family].values() for p in g["profile"]]
    pairs = sum(p["ordered_pairs"] for p in profiles)
    means = sum(len(p["mean_hamming"]) for p in profiles)
    require((pairs, len(profiles), means) == (33372, 262, 786), "SimHash coverage")
    print(f"SimHash: {pairs} pairs, {len(profiles)} profiles, {means} Hamming means, "
          "2 metric witnesses")

    curves = data["banding"]["curves"]
    points = sum(len(row["values"]) for row in curves)
    roots = sum("inflection" in row for row in curves)
    masks = sum(2**(row["b"] * row["r"]) for row in curves if "accepted_by_weight" in row)
    require((points, roots, masks) == (1344, 49, 315530), "band coverage")
    print(f"Banding: {points} probabilities, {roots} inflections, {masks} masks, "
          "280 designs, 2 tuning obstructions, 1 binary32 cancellation")


def main():
    check_sources()
    data = read_certificates()
    for domain in DOMAINS:
        module = runpy.run_path(str(ROOT / "proofs" / (domain + ".py")))
        module["verify"](data[domain])
    summary(data)


if __name__ == "__main__":
    main()
