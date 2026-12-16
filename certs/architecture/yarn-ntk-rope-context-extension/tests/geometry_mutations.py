"""Check semantic and structural rejection separately from the manifest."""

from fractions import Fraction as F
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = spec_from_file_location(name, ROOT / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode(doc):
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("ascii")


def malformed(doc):
    raw = encode(doc)
    yield raw[:-4]
    yield raw.replace(b'"alpha":', b'"alpha": 1, "alpha":', 1)
    for token in (b"true", b"1.0", b"NaN", b"null"):
        yield raw.replace(b'"alpha": 1', b'"alpha": ' + token)
    yield encode({**doc, "unexpected": 0})
    yield encode({key: doc[key] for key in doc if key != "alpha"})
    yield encode({**doc, "tables": doc["tables"][:-1]})
    yield encode({**doc, "tables": doc["tables"][::-1]})
    yield encode({**doc, "beta": 1})
    yield encode({**doc, "alpha": 32, "beta": 1})
    for i in range(2):
        with patch.dict(doc, {"pi": [doc["pi"][i]]*2}):
            yield encode(doc)
    table = doc["tables"][0]
    for key, new in (("base", "65535"), ("dimension", 30), ("length", 4095),
                     ("scale", "64/2"), ("pairs", table["pairs"]*2)):
        with patch.dict(table, {key: new}):
            yield encode(doc)
    # Exercise every field in every band, both sides of each interval,
    # late and early crossings, full turns, and a false crossing.
    for t, i in ((0, 0), (0, 5), (0, 12), (1, 6), (1, 11)):
        row = doc["tables"][t]["pairs"][i]
        for key, old in row.items():
            if isinstance(old, list):
                replacements = [old[:j] + [change] + old[j+1:] for j, value in enumerate(old)
                                for change in ([str(F(value)+1)] if type(value) is str
                                               else [value+1, value-1])]
                if key == "crossing":
                    replacements.append(None)
            elif key == "band":
                replacements = ["ramp" if old != "ramp" else "high"]
            elif old is None:
                replacements = [[1, 6434]]
            elif type(old) is str:
                replacements = [str(F(old)+1)]
            else:
                replacements = [old+1]
            for new in replacements:
                with patch.dict(row, {key: new}):
                    yield encode(doc)
    witness = doc["inverted"]
    with patch.dict(witness, {"indices": [5, 4]}):
        yield encode(doc)
    with patch.dict(witness, {"enclosures": witness["enclosures"][::-1]}):
        yield encode(doc)


def broken_arithmetic(g):
    ramp, rotate, crossing = g.ramp, g.rotate, g.first_crossing
    cases = (
        ("ramp", lambda *args: 1 - ramp(*args), "ramp value"),
        ("ramp", lambda *args: ramp(*args)**2, "ramp value"),
        ("blend", lambda t, s, w: t/s, "ramp identity"),
        ("blend", lambda t, s, w: t, "ramp identity"),
        ("first_crossing", lambda *args: None, "missing crossing"),
        ("first_crossing", lambda *args: crossing(*args) or [1, 4097], "first crossing"),
        ("rotate", lambda p, q, m: rotate(p, q, 1), "relative dot product"),
        ("rotate", lambda p, q, m: rotate(p, q, m+1 if m == 5 else m), "relative dot product"),
        ("rotate", lambda p, q, m: rotate(p[::-1], q, m), "relative dot product"),
    )
    for name, fault, reason in cases:
        with patch.object(g, name, fault):
            yield encode(g.generate()), reason


def main():
    generator, verifier = load("generate_geometry"), load("verify_geometry")
    original = generator.generate()
    verifier.verify(encode(original))
    seen = {sha256(encode(original)).digest()}

    def kill(blob, reason=""):
        key = sha256(blob).digest()
        if key in seen:
            raise RuntimeError("duplicate or ineffective mutation")
        seen.add(key)
        try:
            verifier.verify(blob)
        except ValueError as exc:
            if reason not in str(exc):
                raise
        else:
            raise RuntimeError("undetected geometry mutation")

    for altered in malformed(original):
        kill(altered)
    files = len(seen) - 1
    for altered, diagnostic in broken_arithmetic(generator):
        kill(altered, diagnostic)
    total = len(seen) - 1
    print(f"PASS geometry mutations files={files} arithmetic={total-files} killed={total}/{total}")


if __name__ == "__main__":
    main()
