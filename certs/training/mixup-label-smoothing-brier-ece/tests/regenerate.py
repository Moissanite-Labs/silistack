"""Regenerate in isolation. Only an explicit --write replaces tracked files."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
MODES = ("-I -B", "-I -O -B", "-I -B -W error")
FILES = ("certs/proofs.json", "certs/table.json")


def run(mode, script, work):
    command = [sys.executable, *mode.split(), ROOT / script]
    return subprocess.run(command, cwd=work, stdout=subprocess.PIPE, check=True).stdout


def manifest(files):
    return "".join(f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n"
                   for name in FILES).encode("ascii")


def verify_table(table, certificate):
    name, rows = struct.unpack_from("<8sI", table)
    if name != b"BRIER001" or rows != 262383 or len(table) != 12 + 136 * rows:
        raise ValueError("batch header or length")
    expected = dict(format=name.decode("ascii"), rows=rows, inputs=8, outputs=26,
                    bytes_per_row=136, sha256=hashlib.sha256(table).hexdigest())
    if certificate != (json.dumps(expected, indent=2, sort_keys=True) + "\n").encode("ascii"):
        raise ValueError("batch certificate")


def mutate_table(table, certificate):
    fields = json.loads(certificate)
    for key, value in fields.items():
        replacement = value + 1 if type(value) is int else value[::-1]
        modified = json.dumps({**fields, key: replacement}, indent=2, sort_keys=True)
        try:
            verify_table(table, (modified + "\n").encode("ascii"))
        except ValueError:
            continue
        raise RuntimeError(f"surviving table field: {key}")
    print(f"table certificate {len(fields)}/{len(fields)} killed")


def generate(work, mode):
    (work / "certs").mkdir()
    files = {name: run(mode, script, work)
             for name, script in zip(FILES, ("oracle.py", "batch.py"), strict=True)}
    for name, content in files.items():
        (work / name).write_bytes(content)
    run(mode, "verify.py", work)
    table = (work / "table.bin").read_bytes()
    verify_table(table, files["certs/table.json"])
    files["SHA256SUMS"] = manifest(files)
    return files


def main():
    if sys.argv[1:] not in ([], ["--write"]):
        raise SystemExit("expected no argument or --write")
    write = bool(sys.argv[1:])
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    binary = build / "table.bin"
    expected = None
    for mode in MODES:
        with TemporaryDirectory(dir=build) as temp:
            work = Path(temp)
            files = generate(work, mode)
            if expected is None:
                expected = files
                (work / "table.bin").replace(binary)
            elif files != expected or binary.read_bytes() != (work / "table.bin").read_bytes():
                raise ValueError(f"regeneration differs in mode {mode}")
            if not write:
                for name, content in files.items():
                    if (ROOT / name).read_bytes() != content:
                        raise ValueError(f"regeneration differs from {name}")
                run(mode, "verify.py", ROOT)
                print(mode, run(mode, "tests/proofs.py", ROOT).decode().strip())
    if not write:
        mutate_table(binary.read_bytes(), expected["certs/table.json"])
    else:
        (ROOT / "certs").mkdir(exist_ok=True)
        for name, content in expected.items():
            (ROOT / name).write_bytes(content)
    print("identical proofs, batch, table certificate and SHA256SUMS in three modes")


if __name__ == "__main__":
    main()
