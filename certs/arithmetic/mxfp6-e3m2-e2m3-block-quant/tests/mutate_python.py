"""Check that isolated generator faults and corrupt certificates are rejected."""

import ast
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "generate.py"
VERIFIER = ROOT / "verify.py"
PYTHON = [sys.executable, "-I", "-B", "-W", "error"]

# Each substitution must run successfully and change the indicated evidence.
FAULTS = [
    ("-magnitude if code & 32", "magnitude if code & 32",
     "formats.E3M2.values[33]"),
    ("max(1, exponent)", "max(0, exponent)", "formats.E3M2.min_subnormal"),
    ("and lower % 2:", "and not lower % 2:", "formats.E3M2.cells[0].tie_code"),
    ("range(first, 31)", "range(first, 30)", "formats.E3M2.cells length"),
    ("step = values[start + 1]", "step = values[start + 2]", "formats.E3M2.binades[0].step"),
    ("peak = max(gaps", "peak = min(gaps", "formats.E3M2.binades[0].peak_at"),
    ("- midpoint) / midpoint", "- midpoint) / values[lower]",
     "formats.E3M2.cells[0].relative_error"),
    ('decode("E2M3", 1) / decode("E3M2", 1)', 'decode("E3M2", 1) / decode("E2M3", 1)',
     "ratios.span"),
    ("SIZE * 6 // 8", "SIZE * 8 // 8", "block.payload_bytes"),
    ("return 127", "return 0", "scales.zero_block"),
    ("min(254, max(0,", "min(255, max(0,", "scales.clamps[1].scale_code"),
    ("power(safe - 127)", "power(safe - 126)", "saturation[0].safe_scale_code"),
    ("quantise(fmt, x / scale)", "quantise(fmt, x * scale)", "outlier.E2M3.codes[0]"),
    ("return lower |", "return max(1, lower) |", "outlier.E2M3.codes[1]"),
    ("x - scale * decode", "x - decode", "outlier.E2M3.mse"),
    ("(i & j).bit_count()", "(i & j)", "flat.inputs"),
    ("step = power(-10)", "step = power(-12)", "double_rounding.binary16"),
    ("via = quantise(fmt, binary16)", "via = quantise(fmt, x)", "double_rounding.via_code"),
]

# Exercise strict parsing and checks on evidence from both formats.
TAMPERS = [
    (("outlier", "E2M3", "codes", 1), False),
    (("flat", "E2M3", "mse"), "2/2048"),
    (("formats", "E2M3", "values", 63), "15/2"),
    (("formats", "E3M2", "cells", 26, "lower_code"), 31),
    (("scales", "finite", 254), "1"),
    (("scales", "nan"), 0),
    (("double_rounding", "via_error"), "255/4096"),
    (("theorems", 0), "unverified statement"),
]


def check_literals(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if ((isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)))
                or (isinstance(node, ast.Name) and node.id in {"float", "complex"})):
            raise ValueError(f"inexact numeric literal or name in {path.name} line {node.lineno}")


def generate(script, output):
    subprocess.run([*PYTHON, script, "--output", output], check=True, stdout=subprocess.DEVNULL)
    return output.read_bytes()


def require_rejection(path, reason):
    result = subprocess.run([*PYTHON, VERIFIER, path], capture_output=True, text=True)
    lines = result.stderr.splitlines()
    if (result.returncode != 1 or result.stdout or len(lines) != 1
            or not lines[0].startswith("rejected certificate: " + reason)):
        raise RuntimeError(f"expected rejection for {reason}, got {result}")


def suite(work):
    for script in [GENERATOR, VERIFIER]:
        check_literals(script)
    output = work / "evidence.json"
    original = generate(GENERATOR, output)
    subprocess.run([*PYTHON, VERIFIER, output], check=True, stdout=subprocess.DEVNULL)
    source = GENERATOR.read_text(encoding="utf-8")
    mutant = work / "mutant.py"
    for before, after, field in FAULTS:
        if source.count(before) != 1:
            raise ValueError(f"mutation needs exactly one source location for {field}")
        mutant.write_text(source.replace(before, after), encoding="utf-8")
        output.unlink()
        if generate(mutant, output) == original:
            raise ValueError(f"ineffective mutation for {field}")
        require_rejection(output, "certificate." + field)

    for path, value in TAMPERS:
        doc = json.loads(original)
        field = "certificate"
        target = doc
        for key in path[:-1]:
            field += f".{key}" if isinstance(key, str) else f"[{key}]"
            target = target[key]
        key = path[-1]
        field += f".{key}" if isinstance(key, str) else f"[{key}]"
        target[key] = value
        output.write_text(json.dumps(doc), encoding="ascii")
        require_rejection(output, field)

    malformed = [
        (b'{"block":null,', "duplicate field"),
        (b'{"extra":1.0,', "non-integer JSON number"),
        (b'{"extra":NaN,', "non-integer JSON number"),
        (b'{"extra":0,', "certificate keys"),
    ]
    for prefix, message in malformed:
        output.write_bytes(prefix + original[1:])
        require_rejection(output, message)

    faults = len(FAULTS)
    tampers = len(TAMPERS) + len(malformed)
    print(f"Python mutations killed {faults}/{faults}, certificate changes rejected "
          f"{tampers}/{tampers}")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        suite(Path(directory))
