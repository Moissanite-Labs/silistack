"""Generate or independently check the portable exact certificate bundle."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
# Isolated interpreters omit the script directory. Use just this fixed location.
sys.path.insert(0, str(ROOT))
from proofs import binary32, packing, quantisation

DOMAINS = {"binary32": binary32, "packing": packing, "quantisation": quantisation}
MUTATIONS = {"binary32": 10, "packing": 31, "quantisation": 19}


def require(test, message):
    if not test:
        raise ValueError(message)


def check_sources():
    for path in [Path(__file__), *sorted(ROOT.joinpath("proofs").glob("*.py"))]:
        for node in ast.walk(ast.parse(path.read_bytes(), filename=path.name)):
            if (isinstance(node, (ast.Div, ast.Assert))
                    or isinstance(node, ast.Constant) and type(node.value).__name__ in ("float", "complex")
                    or isinstance(node, ast.Name) and node.id in ("float", "complex")):
                raise ValueError(f"non-exact operation or assertion in {path.name}")


def encode(payload):
    # Keep large tables compact, one independently readable claim per line.
    entries = [f"  {json.dumps(key)}: {json.dumps(value, sort_keys=True)}"
               for key, value in sorted(payload.items())]
    return ("{\n" + ",\n".join(entries) + "\n}\n").encode("ascii")


def check_types(value):
    if type(value) is dict:
        for item in value.values():
            check_types(item)
    elif type(value) is list:
        for item in value:
            check_types(item)
    elif type(value) not in (int, str):
        raise ValueError("only integer and string leaves are permitted")


def reject_number(token):
    raise ValueError(f"non-integer token {token}")


def decode(data):
    claims = json.loads(data, parse_float=reject_number, parse_constant=reject_number)
    require(type(claims) is dict, "expected a mapping of certificates")
    check_types(claims)
    # Also catches duplicate keys, alternate encodings and trailing bytes.
    require(data == encode(claims), "non-canonical certificate file")
    return claims


def manifest(files):
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                   for name, data in sorted(files.items())).encode("ascii")


def validate(module, claims):
    names = module.THEOREMS + module.COUNTEREXAMPLES
    require(len(set(names)) == len(names) and set(names) == claims.keys(),
            "wrong claim inventory")
    check_types(claims)
    module.verify(claims)


def generate(directory):
    files = {}
    for name, module in DOMAINS.items():
        claims = module.generate()
        validate(module, claims)
        files[f"certificates/{name}.json"] = encode(claims)
    directory.joinpath("certificates").mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        directory.joinpath(path).write_bytes(data)
    directory.joinpath("SHA256SUMS").write_bytes(manifest(files))


def challenge(module, claims):
    # No hashes, regenerated answers or byte comparisons guard these mutations.
    killed = set()
    seen = set()
    for label, bad in module.mutations(claims):
        key = encode(bad)
        require(label not in killed and key not in seen and bad != claims,
                "duplicate or empty mutation")
        seen.add(key)
        try:
            validate(module, bad)
        except ValueError:
            killed.add(label)
        else:
            raise ValueError(f"surviving mutation in {module.__name__} ({label})")
    return len(killed)


def verify(directory):
    paths = sorted(directory.joinpath("certificates").iterdir())
    require([p.name for p in paths] == [f"{s}.json" for s in sorted(DOMAINS)],
            "unexpected certificate inventory")
    files = {}
    theorems = counterexamples = killed = 0
    for path in paths:
        module = DOMAINS[path.stem]
        data = path.read_bytes()
        claims = decode(data)
        validate(module, claims)
        count = challenge(module, claims)
        require(count == MUTATIONS[path.stem], "incomplete mutation inventory")
        killed += count
        require(data == encode(module.generate()), "certificate differs from regeneration")
        theorems += len(module.THEOREMS)
        counterexamples += len(module.COUNTEREXAMPLES)
        files[f"certificates/{path.name}"] = data
    require(directory.joinpath("SHA256SUMS").read_bytes() == manifest(files),
            "SHA256SUMS mismatch")
    print(f"Exact certificates: {theorems} theorems, {counterexamples} counterexamples. "
          f"Python mutations killed: {killed}/{sum(MUTATIONS.values())} (includes 243..255).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--generate", type=Path, metavar="DIR")
    actions.add_argument("--verify", type=Path, default=ROOT, metavar="DIR")
    args = parser.parse_args()
    check_sources()
    if args.generate is not None:
        generate(args.generate)
    else:
        verify(args.verify)


if __name__ == "__main__":
    main()
