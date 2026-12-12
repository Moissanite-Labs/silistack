"""Run each full verifier and bound each process's Linux peak resident set."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

CORPUS = "data/certificates.txt"
LIMIT_KIB = 250 * 1024


def modes():
    for warn in ([], ["-W", "error"]):
        for optimize in ([], ["-O"]):
            yield [sys.executable, "-I", *optimize, "-B", *warn, "python/verify.py"]
    for executable in ("build/verify", "build/sanitize"):
        yield [executable]
        yield [executable, "--scalar"]


def main():
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("set OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''")
    source = Path(CORPUS).read_bytes()
    expected = hashlib.sha256(source).hexdigest().encode("ascii") + b"\n"
    if source.count(b"\n") != 108:
        raise ValueError("expected a header and 107 records")
    feature = subprocess.check_output(["build/verify", "--features"]).strip().decode()
    print(f"107 records  {feature}  sha256={expected.decode().strip()}", flush=True)
    peak = 0
    for command in modes():
        start = monotonic_ns()
        with subprocess.Popen([*command, CORPUS], stdout=subprocess.PIPE) as proc:
            output = proc.stdout.read()
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        elapsed = monotonic_ns() - start
        peak = max(peak, usage.ru_maxrss)
        name = " ".join([Path(command[0]).name, *command[1:]])
        if proc.returncode or output != expected:
            raise ValueError(f"{name} failed or digest differs")
        print(f"{name}  {elapsed} ns  {usage.ru_maxrss} KiB  OK", flush=True)
        if peak >= LIMIT_KIB:
            raise ValueError(f"peak RSS {peak} KiB exceeds bound")
    print(f"8 byte-identical digests  peak RSS {peak} KiB")


if __name__ == "__main__":
    main()
