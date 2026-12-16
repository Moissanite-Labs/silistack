"""Check the dataset inventory, regenerate in memory and run isolated verifiers."""

import ast
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SUITES = ("core", "native", "period", "precision")


def check_source(path):
    for node in ast.walk(ast.parse(path.read_bytes(), filename=path.name)):
        if isinstance(node, ast.Assert):
            raise ValueError(f"optimization-sensitive check in {path.name}")
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise ValueError(f"inexact constant in {path.name}")


def main():
    for script in [*ROOT.glob("*.py"), *(ROOT/"proofs").glob("*.py")]:
        check_source(script)
    datasets = [f"data/{name}.jsonl" for name in SUITES]
    if sorted(f"data/{p.name}" for p in (ROOT/"data").iterdir()) != datasets:
        raise ValueError("unexpected dataset inventory")
    flags = ["-I", *(["-O"] if sys.flags.optimize else []), "-B"]
    for policy in sys.warnoptions:
        flags.extend(["-W", policy])
    python = [sys.executable, *flags]
    manifest = []
    for name, path in zip(SUITES, datasets):
        data = (ROOT/path).read_bytes()
        manifest.append(f"{sha256(data).hexdigest()}  {path}\n")
        generated = subprocess.check_output([*python, f"proofs/{name}_generate.py"], cwd=ROOT)
        if data != generated:
            raise ValueError(f"{path} differs from regeneration")
        subprocess.run([*python, f"proofs/{name}_verify.py"], cwd=ROOT, check=True)
    if (ROOT/"SHA256SUMS").read_bytes() != "".join(manifest).encode():
        raise ValueError("manifest mismatch")
    print("regeneration, hashes and independent verification passed")


if __name__ == "__main__":
    main()
