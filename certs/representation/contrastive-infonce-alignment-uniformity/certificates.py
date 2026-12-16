"""Produce, verify and mutation-test the canonical rational certificates."""

import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
# Number of data edits and producer edits required for each domain.
MUTATION_COUNTS = {"geometry": (17, 4), "contrastive": (15, 5), "binary32": (9, 3)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_source(path):
    """Catch accidental inexact constants and checks that vanish under -O."""
    source = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise ValueError(f"{path.name} line {node.lineno} has an inexact literal")
        if isinstance(node, ast.Name) and node.id in {"float", "complex"}:
            raise ValueError(f"{path.name} line {node.lineno} uses inexact arithmetic")
        if isinstance(node, ast.Assert):
            raise ValueError(f"{path.name} line {node.lineno} has a removable check")
    return source


def check_types(value):
    if type(value) is list:
        for item in value:
            check_types(item)
    elif type(value) is dict:
        for key, item in value.items():
            require(type(key) is str, "invalid object key")
            check_types(item)
    else:
        require(type(value) in (int, str), "expected an integer or exact text")


def encode(records):
    check_types(records)
    return (json.dumps(records, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def reject_number(_):
    raise ValueError("only integral JSON numbers are supported")


def decode(data):
    records = json.loads(data.decode("ascii"), parse_float=reject_number,
                         parse_constant=reject_number)
    require(data == encode(records), "non-canonical certificate or duplicate key")
    return records


def test_mutations(domain, module, records, source):
    """Require semantic rejection before any comparison to the stored digest."""
    killed = 0
    labels = set()
    clean = encode(records)
    for label, variant in module["mutations"](records):
        require(label not in labels, f"{domain} duplicate mutation {label}")
        labels.add(label)
        require(encode(variant) != clean, f"{domain} inert mutation {label}")
        try:
            module["verify"](variant)
        except ValueError:
            killed += 1
            continue
        raise ValueError(f"{domain} accepted {label}")
    require(labels and encode(records) == clean, f"{domain} invalid mutation suite")
    module["verify"](records)

    # Load one change to the producer at a time. A syntax error, a crash or
    # an unchanged output fails the suite, as does a surviving mutation.
    edits = SOURCE_EDITS[domain]
    with TemporaryDirectory() as directory:
        path = Path(directory) / f"{domain}.py"
        for before, after in edits:
            require(source.count(before) == 1, f"ambiguous source target {before}")
            path.write_text(source.replace(before, after), encoding="utf-8")
            variant = run_path(str(path))["generate"]()
            require(encode(variant) != clean, f"ineffective source edit {before}")
            try:
                module["verify"](variant)
            except ValueError:
                killed += 1
                continue
            raise ValueError(f"{domain} accepted source edit {before}")
    require((len(labels), len(edits)) == MUTATION_COUNTS[domain],
            f"{domain} incomplete mutation coverage")
    print(f"{domain} rejected {len(labels)} data and {len(edits)} source mutations")
    return killed


SOURCE_EDITS = {
    "geometry": (
        ("scale**4)", "scale**2)"),
        ("sum(pairs) + k", "sum(pairs) - k"),
        ("str(max(pairs))", "str(min(pairs))"),
        ("Q(2 * gram[i][j], scale**2)", "Q(gram[i][j], scale**2)"),
    ),
    "contrastive": (
        ("_BATCH[0][0] - x", "x - _BATCH[0][0]"),
        ("int(i == j) - pj", "int(i == j) + pj"),
        ("p[1] / (1 - p[0])", "p[1] / (1 + p[0])"),
        ("str(g - 5)", "str(g + 5)"),
        ("comb(2, k) * 7", "comb(2, k) * 8"),
    ),
    "binary32": (
        ("log_sum_exp_bits=round_word(shift + value(log_word))",
         "log_sum_exp_bits=round_word(value(log_word))"),
        ("value(weights[0]) / value(acc)", "value(weights[1]) / value(acc)"),
        ("str(logits[0] - x)", "str(x - logits[0])"),
    ),
}


def run(write, mutate):
    outputs = {}
    counts = Counter()
    names = set()
    kills = 0
    for domain in MUTATION_COUNTS:
        path = ROOT / "proofs" / f"{domain}.py"
        source = inspect_source(path)
        module = run_path(str(path))
        filename = f"certificates/{domain}.json"
        generated = encode(module["generate"]())
        records = decode(generated if write else (ROOT / filename).read_bytes())
        module["verify"](records)
        require(encode(records) == generated, f"{filename} differs on regeneration")
        for record in records:
            name, kind = record["name"], record["kind"]
            require(name not in names and kind in {"theorem", "counterexample"},
                    f"invalid record {name}")
            names.add(name)
            counts[kind] += 1
        outputs[filename] = generated
        if mutate:
            kills += test_mutations(domain, module, records, source)

    require(counts == {"theorem": 10, "counterexample": 8}, "incomplete proof coverage")
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                       for name, data in sorted(outputs.items())).encode("ascii")
    if write:
        (ROOT / "certificates").mkdir(exist_ok=True)
        for name, data in outputs.items():
            (ROOT / name).write_bytes(data)
        (ROOT / "SHA256SUMS").write_bytes(manifest)
    else:
        require((ROOT / "SHA256SUMS").read_bytes() == manifest, "SHA256SUMS differs")
        files = {p.name for p in (ROOT / "certificates").iterdir()}
        require(files == {Path(name).name for name in outputs}, "unexpected certificate file")
    print(f"Verified {counts['theorem']} theorems and {counts['counterexample']} counterexamples")
    print(f"SHA256SUMS {hashlib.sha256(manifest).hexdigest()}")
    if mutate:
        total = sum(data + code for data, code in MUTATION_COUNTS.values())
        require(kills == total, "surviving mutation")
        print(f"Python mutations killed {kills}/{total} ({100*kills//total}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="replace the verified proof files")
    mode.add_argument("--mutate", action="store_true", help="check targeted changes")
    args = parser.parse_args()
    run(args.write, args.mutate)
