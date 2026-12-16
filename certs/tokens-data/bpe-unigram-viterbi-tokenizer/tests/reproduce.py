"""Regenerate each artefact in isolation, including the manifest itself."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ("certs/batch.json", "certs/lengths.txt", "certs/proofs.json")
MANIFEST = "SHA256SUMS"
MODES = (("-I", "-B"), ("-I", "-O", "-B"), ("-I", "-B", "-W", "error"))


def regenerate(folder, flags):
    print("Regenerating", *flags, flush=True)
    (folder / "certs").mkdir(exist_ok=True)
    for source in ("oracle.py", "batch.py"):
        subprocess.run([sys.executable, *flags, ROOT / source, "--write"],
                       cwd=folder, check=True)
    lines = []
    for name in ARTIFACTS:
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    (folder / MANIFEST).write_bytes("".join(lines).encode("ascii"))


def main(args):
    if args == ["--write"]:
        regenerate(ROOT, MODES[-1])
        return
    if args:
        sys.exit("usage: reproduce.py [--write]")
    for mode in MODES:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            regenerate(folder, mode)
            for name in (*ARTIFACTS, MANIFEST):
                if (folder / name).read_bytes() != (ROOT / name).read_bytes():
                    sys.exit(f"regeneration mismatch in {name}")
    print("All three isolated modes reproduced every byte and SHA256SUMS")


if __name__ == "__main__":
    main(sys.argv[1:])
