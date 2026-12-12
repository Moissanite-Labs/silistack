"""Require specific errors when a faulty producer also replaces the checksums."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = [sys.executable, "-I", "-B"]
if sys.flags.optimize:
    PYTHON.append("-O")
if "error" in sys.warnoptions:
    PYTHON.extend(["-W", "error"])

# Each replacement must still produce a complete, checksummed corpus.
FAULTS = [
    ("prefix", "enumerate(pmf, start=1)", "enumerate(pmf, start=0)"),
    ("prefix", "live *= rate", "live = rate"),
    ("depth", "c = head + kv", "c = head"),
    ("depth", "if previous >= current:", "if previous > current:"),
    ("depth", "threshold=c * speed", "threshold=c * mean"),
    ("markov", "bias=mean - independent", "bias=Q(0)"),
    ("rejection", "zip(kept, residual)", "zip(kept, p)"),
    ("rejection", "q.index(max(q))", "q.index(min(q))"),
]


def rejected(directory, message):
    proc = subprocess.run([*PYTHON, "verify.py"], cwd=directory, capture_output=True,
                          text=True, timeout=30, check=False)
    if proc.returncode != 1 or not proc.stderr.startswith(message):
        raise RuntimeError(f"expected {message!r}, got {proc.returncode}, {proc.stderr!r}")


def main():
    source = (ROOT / "generate.py").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        shutil.copyfile(ROOT / "verify.py", work / "verify.py")
        for table, good, bad in FAULTS:
            if source.count(good) != 1:
                raise ValueError(f"stale mutation for {good!r}")
            (work / "generate.py").write_text(source.replace(good, bad), encoding="utf-8")
            subprocess.run([*PYTHON, "generate.py", "--write"], cwd=work, check=True,
                           stdout=subprocess.DEVNULL, timeout=30)
            data = work / "data"
            for line in (data / "SHA256SUMS").read_text(encoding="ascii").splitlines():
                digest, name = line.split()
                if digest != hashlib.sha256((data / name).read_bytes()).hexdigest():
                    raise ValueError("producer failed to certify its mutant")
            rejected(work, f"certificate mismatch at {table} line ")

        shutil.copytree(ROOT / "data", work / "data", dirs_exist_ok=True)
        path = work / "data" / "depth.jsonl"
        rows = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(rows[:-1]))
        rejected(work, "missing or extra depth line 637")
        path.write_bytes(b"".join(rows) + rows[-1])
        rejected(work, "missing or extra depth line 638")
        path.write_bytes(b"".join(rows))
        (work / "data" / "SHA256SUMS").write_bytes(b"")
        rejected(work, "checksums")
    print(f"source_mutations_caught={len(FAULTS)} file_corruptions_caught=3")


if __name__ == "__main__":
    main()
