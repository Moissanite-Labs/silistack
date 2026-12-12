#!/usr/bin/env python3
"""Compile and run corresponding single-site Python and C scalar source mutants."""

from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashkv import native as k, oracle
from scripts.mutations import C, PY, ROOT, variants

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", WEIGHTS="0")


def probes():
    """All expected values are independent of either subject's source text."""
    d = 128
    scores, rows = k.uneven(d)
    values = sum(rows, [])
    exact = [oracle.average(scores, col) for col in zip(*rows)]
    yield ("attention", (scores, values, 32),
           k.header(k.ATTENTION, len(scores), d, 32) + k.binary(scores) + k.binary(values),
           lambda data: max(map(k.error, k.decode(data), exact)) < Q(1, 1 << 16))
    x = [(j**3 + 11*j + 17) % 103 - 51 for j in range(d)]
    target = oracle.walsh(x)
    yield ("fwht", (x,), k.header(k.FWHT, 1, d, 0) + k.binary(x),
           lambda data: k.decode(data) == target)
    for bits in (4, 2):
        keys, query = k.mixed(d, bits)
        scales, codes, decoded = oracle.nearest(keys, bits)
        payload = k.binary(scales) + codes
        expected = oracle.dots(query, decoded)
        yield ("pack", (list(map(float, keys)), bits),
               k.header(k.PACK, 5, d, bits) + k.binary(keys),
               lambda data, p=payload: data == p)
        yield ("dot", (list(map(float, query)), list(map(float, scales)), codes, bits),
               k.header(k.DOT, 5, d, bits) + k.binary(query) + payload,
               lambda data, t=expected: k.decode(data) == t)


def interpreted(src, name, args):
    namespace = {}
    exec(compile(src, "<candidate>", "exec"), namespace)
    result = namespace[name](args[0].copy(), *args[1:])
    return k.binary(result[0]) + result[1] if name == "pack" else k.binary(result)


def compiled(work, mode):
    flags = ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
             "-fno-tree-vectorize", "-DKV_SCALAR_ONLY", "-I", str(ROOT / "csrc")]
    if mode == "optimized":
        flags += ["-O3"]
    else:
        flags += ["-O1", "-fsanitize=address,undefined", "-no-pie",
                  "-fno-omit-frame-pointer", "-fno-sanitize-recover=all"]
    obj = work / "driver.o"
    src = work / "variant.c"
    exe = work / "run"
    subprocess.run(flags + ["-c", ROOT / "csrc/driver.c", "-o", obj], check=True)

    def build(text):
        src.write_text(text)
        subprocess.run(flags + [src, obj, "-o", exe, "-lm"], check=True)
        return exe

    return build


def run(only_python):
    edits = variants()
    cases = list(probes())
    count = len(edits)
    for i in (3, 4):
        k.require(len({e[i] for e in edits}) == count >= 120, "duplicate or missing edits")
    modes = ["python"] if only_python else ["python", "optimized", "sanitized"]
    summary = {}
    with tempfile.TemporaryDirectory() as directory:
        for mode in modes:
            build = None if mode == "python" else compiled(Path(directory), mode)
            passed = []
            replies = set()
            for idx, (family, before, after, py, c) in enumerate([("", "", "", PY, C)] + edits):
                exe = build(c) if build else None
                outcomes, outputs = [], []
                for name, args, request, check in cases:
                    if family and name != family:
                        continue
                    data = (k.execute(exe, "scalar", request) if exe
                            else interpreted(py, name, args))
                    outcomes.append(check(data))
                    outputs.append(data)
                k.require(outcomes, family)
                if idx:
                    replies.add((family, *outputs))
                if idx == 0:
                    k.require(all(outcomes), f"unmodified {mode} rejected")
                elif all(outcomes):
                    print(mode, "survived", idx, family, before, "->", after, file=sys.stderr)
                    passed.append(idx)
            k.require(not passed, (mode, passed))
            k.require(len(replies) >= 120, (mode, "too few distinct numerical outcomes"))
            summary[mode] = count
    labels = [" | ".join(e[:3]) for e in edits]
    return {"killed": summary, "distinct": count, "families": Counter(e[0] for e in edits),
            "edits_sha256": sha256("\n".join(labels).encode()).hexdigest()}


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--python"]):
        raise SystemExit("usage: mutate.py [--python]")
    print(json.dumps(run(len(sys.argv) == 2), sort_keys=True))
