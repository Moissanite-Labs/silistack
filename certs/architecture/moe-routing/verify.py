"""Offline regeneration, cross-language parity and byte-for-byte replay."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODES = ((), ("-O",), ("-W", "error"), ("-O", "-W", "error"))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", WEIGHTS="0",
           LC_ALL="C", ASAN_OPTIONS="halt_on_error=1:detect_leaks=1:quarantine_size_mb=8",
           UBSAN_OPTIONS="halt_on_error=1")
SAMPLE = b'{"scores":[["1/3",0],[2,1]],"k":1,"gamma":1}'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def rss():
    # The Linux process high-water mark starts at exec. RUSAGE_SELF can
    # include a launcher that previously occupied this same PID.
    with open("/proc/self/status", encoding="ascii") as f:
        own = next(int(line.split()[1]) for line in f if line.startswith("VmHWM:"))
    return max(own, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def execute(path, args, data=b"", code=0):
    completed = subprocess.run(args, input=data, cwd=path, env=ENV, capture_output=True)
    require(completed.returncode == code and not completed.stderr,
            f"{args} exited {completed.returncode}\n"
            + completed.stderr.decode(errors="replace")[-3000:])
    require(rss() < 250 * 1024, "RSS limit exceeded")
    return completed.stdout


def prepare(path):
    for sub in ("moe_certs", "tests", "csrc"):
        shutil.copytree(ROOT / sub, path / sub, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("Makefile", "run.py"):
        shutil.copyfile(ROOT / name, path / name)
    for src in path.rglob("*.py"):
        tree = ast.parse(src.read_text(encoding="utf-8"))
        require(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), str(src))
    (path / "build").mkdir()


def python_checks(path):
    baseline = None
    for mode in MODES:
        def py(name, *args, data=b"", code=0):
            return execute(path, [sys.executable, "-I", "-B", *mode, name, *args], data, code)
        record = py("run.py", "emit")
        require(py("run.py", "verify", data=record) == b"ACCEPT\n", "valid CLI record")
        for bad in (b"", b"0" + record, record[:-1], record + record):
            require(py("run.py", "verify", data=bad, code=1) == b"REJECT\n", "bad CLI record")
        require(py("run.py", "solve", data=b"{}", code=1) == b"REJECT\n", "invalid problem")
        probe = py("tests/probe.py", "build")
        observed = {
            "certificate.txt": record, "report.json": py("run.py", "report"),
            "example.json": py("run.py", "solve", data=SAMPLE), "probe": probe,
        }
        for name in ("expected", "clean", "cases.bin", "mutations.tsv"):
            observed[name] = (path / "build" / name).read_bytes()
        if baseline is None:
            baseline = observed
        require(baseline == observed, f"interpreter drift {mode}")
    return baseline


def run(path):
    prepare(path)
    outputs = python_checks(path)
    inputs = outputs.pop("cases.bin")
    clean, mutated = outputs.pop("clean"), outputs.pop("expected")
    checks = json.loads(outputs.pop("probe"))
    require(checks["mutants_total"] == checks["mutants_killed"] == 176, "mutation count")
    execute(path, ["make", "-s", "native-tests"])
    for suffix in ("", "-san"):
        for name, expected in (("control", clean), ("variants", mutated)):
            observed = execute(path, [f"build/{name}{suffix}"], inputs)
            require(observed == expected, f"verdict mismatch {name}{suffix}")
    native = []
    backends = []
    for suffix in ("", "-san", "-scalar"):
        result = json.loads(execute(path, [f"build/bench{suffix}", "--check"]))
        backends.append(result.pop("backend"))
        native.append(result)
    require(backends[0] == backends[1] and backends[2] == "scalar", "backend selection")
    require(native[0] == native[1] == native[2], "native parity failure")
    require(native[0]["mismatches"] == 0 and native[0]["cases"] == 340, "incomplete grid")
    checks.update(native=native[0], python_modes=len(MODES), native_verifiers=2)
    outputs["checks.json"] = (json.dumps(checks, sort_keys=True, indent=2)+"\n").encode()
    outputs["verdicts.txt"] = mutated
    return outputs, backends[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="use three fresh build trees")
    parser.add_argument("--record", action="store_true", help="replace deterministic evidence")
    args = parser.parse_args()
    evidence = ROOT / "evidence"
    baseline = None
    for i in range(3 if args.replay else 1):
        with tempfile.TemporaryDirectory(prefix="moe-") as tmp:
            results, backend = run(Path(tmp))
        if baseline is None:
            baseline = results
        require(baseline == results, "isolated replays differ")
        h = hashlib.sha256()
        for name, data in sorted(results.items()):
            h.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
        print(f"run={i+1} backend={backend} evidence_sha256={h.hexdigest()} "
              f"peak_rss_kib={rss()}", flush=True)
    if args.record:
        evidence.mkdir(exist_ok=True)
        for name, data in baseline.items():
            (evidence / name).write_bytes(data)
    for name, data in baseline.items():
        require((evidence / name).read_bytes() == data, f"evidence drift {name}")


if __name__ == "__main__":
    main()
