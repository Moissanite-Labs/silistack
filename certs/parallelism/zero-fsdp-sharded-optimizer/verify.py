"""Regenerate every certificate, check its semantics and test the checkers."""

import ast
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PROOFS = ROOT / "proofs"
DATA = ROOT / "data"
MANIFEST = ROOT / "SHA256SUMS"
SUITES = ("accounting", "crossover", "rounding", "native")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_sources():
    for source in [Path(__file__), *PROOFS.glob("*.py")]:
        for node in ast.walk(ast.parse(source.read_bytes())):
            location = f"{source.name}:{getattr(node, 'lineno', 0)}"
            require(not isinstance(node, ast.Assert), f"removable check in {location}")
            if source.name.endswith(("_generate.py", "_verify.py")):
                require(not isinstance(node, ast.Div), f"unchecked division in {location}")
            if isinstance(node, ast.Constant):
                require(type(node.value) not in (float, complex), f"inexact literal in {location}")
            if isinstance(node, ast.Call):
                require(getattr(node.func, "id", None) not in ("float", "complex"),
                        f"inexact conversion in {location}")


def load_script(name):
    spec = spec_from_file_location(name, PROOFS / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate(path):
    # Preserve optimisation and warning policy across the interpreter boundary.
    flags = ["-I", "-B"]
    if sys.flags.optimize:
        flags.append("-O")
    for item in sys.warnoptions:
        flags.extend(["-W", item])
    return subprocess.check_output([sys.executable, *flags, path])


def split(suite, blob):
    if suite != "native":
        return {suite + ".json": blob}
    # Keep the two table parts individually readable by size-limited scanners.
    rows = blob.splitlines(keepends=True)
    return {"native-0.txt": b"".join(rows[:4099]), "native-1.txt": b"".join(rows[4099:])}


def manifest(tables):
    return "".join(f"{sha256(content).hexdigest()}  data/{name}\n"
                   for name, content in sorted(tables.items())).encode("ascii")


def main(write):
    check_sources()
    mutations = load_script("mutations")
    tables = {}
    theorems = counterexamples = fields = edits = 0
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for suite in SUITES:
            producer = PROOFS / (suite + "_generate.py")
            fresh = generate(producer)
            pieces = split(suite, fresh)
            tables.update(pieces)
            # Validate the committed artefacts directly on a normal run.
            blob = fresh if write else b"".join((DATA / name).read_bytes() for name in pieces)
            target = work / suite
            target.write_bytes(blob)
            verify = load_script(suite + "_verify").verify
            verify(target)
            if suite != "native":
                obj = json.loads(blob)
                theorems += len(obj["theorems"])
                counterexamples += len(obj["counterexamples"])
            if not write:
                for name, expected in pieces.items():
                    require((DATA / name).read_bytes() == expected, f"{name} differs")
                fields += mutations.corrupt(suite, blob, verify, work)
                edits += mutations.alter(suite, producer, blob, generate, verify, work)

    digest = manifest(tables)
    if write:
        DATA.mkdir(exist_ok=True)
        for name, content in tables.items():
            (DATA / name).write_bytes(content)
        MANIFEST.write_bytes(digest)
        print("Rebuilt certificates and SHA256SUMS")
        return
    require({p.name for p in DATA.iterdir()} == set(tables), "data inventory differs")
    require(MANIFEST.read_bytes() == digest, "SHA256SUMS differs")
    print(f"{theorems} theorems, {counterexamples} counterexamples. "
          f"All {len(tables)} files and SHA256SUMS reproduced byte for byte.")
    print(f"Python mutations killed: {fields + edits}/{fields + edits} "
          f"({fields} values, {edits} formulae)")


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--write"]), "expected optional --write")
    main(bool(sys.argv[1:]))
