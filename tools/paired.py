"""Kill matching edits of five Python and C functions on the same query stream."""

import array
import hashlib
import inspect
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from speculative_certs import fixed
from edits import edits
from paired_cases import mismatch, rows

NAMES = ("scan", "draw", "verify", "emit", "cell")
NATIVE = ("sc_scalar", "sc_draw", "sc_verify", "sc_emit", "sc_cell")
C = ROOT / "csrc"
SOURCES = [C / "speculative_avx512.c", C / "tickets.c"]
MODES = {
    "optimized": ["-O3"],
    "sanitized": ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                  "-fno-omit-frame-pointer", "-no-pie"],
}


def native_source():
    source = "\n".join(path.read_text() for path in SOURCES)
    return [re.search(r"^\w+ " + name + r"\(.*?^\}", source, re.M | re.S).group()
            for name in NATIVE]


def generate(folder, cases):
    """Mutate in memory and emit renamed C functions in small translation units."""
    baseline = [getattr(fixed, name) for name in NAMES]
    originals = [inspect.getsource(f) for f in baseline]
    native = native_source()
    declarations, table, functions, report = [], [], [], []
    python_sources, c_sources = set(), set()
    for idx, edit in enumerate([None, *edits()]):
        names, funcs = list(NATIVE), baseline.copy()
        if edit:
            pos = NAMES.index(edit.function)
            py = edit.apply(originals[pos], False)
            code = edit.apply(native[pos], True)
            if py in python_sources or code in c_sources:
                raise ValueError(f"duplicate source mutant {edit}")
            python_sources.add(py)
            c_sources.add(code)
            namespace = vars(fixed).copy()
            exec(compile(py, "<mutant>", "exec"), namespace)
            funcs[pos] = namespace[edit.function]
            names[pos] = f"variant_{idx}"
            code = code.replace(NATIVE[pos], names[pos], 1)
            declarations.append(code[:code.index("{")].strip() + ";")
            functions.append(code)
        table.append("    {" + ", ".join(names) + "},")
        first = next((i for i, row in enumerate(cases, 1)
                      if (not edit or row[0] == pos) and mismatch(funcs, row)), 0)
        if not edit:
            if first:
                raise RuntimeError(f"baseline mismatch at {cases[first-1]}")
        else:
            report.append([edit.function, edit.before, edit.after, first])
    if len(report) < 120:
        raise RuntimeError("insufficient mutations")
    (folder / "subjects.inc").write_text("\n".join([
        *declarations, "static const struct subject subjects[] = {", *table, "};", ""]))
    files = []
    for start in range(0, len(functions), 24):
        src = folder / f"batch{start}.c"
        src.write_text('#include "tickets.h"\ntypedef unsigned __int128 sc_wide;\n'
                       + "\n".join(functions[start:start+24]) + "\n")
        files.append(src)
    return report, files


def execute(command, data=None):
    result = subprocess.run(command, input=data, capture_output=True, timeout=120, check=False)
    if result.returncode or result.stderr:
        raise RuntimeError(f"{command[0]} exit {result.returncode}: {result.stderr.decode()}")
    return result.stdout


def run():
    cases = list(rows())
    data = array.array("Q", (v for row in cases for v in row)).tobytes()
    if len(data) != 21 * 8 * len(cases):
        raise ValueError("bad query size")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        report, files = generate(folder, cases)
        first = [entry[-1] for entry in report]
        if 0 in first:
            raise RuntimeError(f"Python survivors: {[entry for entry in report if not entry[-1]]}")
        for mode, flags in MODES.items():
            exe = folder / mode
            execute(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", *flags,
                     "-I", C, "-I", folder, "-DSC_FORCE_SCALAR", *SOURCES, *files,
                     ROOT / "tests/paired.c", "-o", exe])
            result = list(map(int, execute([exe], data).split()))
            if result[:2] != [len(cases), 0] or len(result) != len(first) + 2:
                raise RuntimeError(f"bad {mode} baseline or output length: {result[:2]}")
            for expected, actual in zip(report, result[2:], strict=True):
                if actual != expected[-1]:
                    raise RuntimeError(f"{mode}: {expected}, native first mismatch {actual}")
    return {
        "queries": len(cases), "distinct_edits": len(report),
        "killed": {mode: len(report) for mode in ("python", *MODES)},
        "columns": ["function", "before", "after", "first_failing_query_1_based"],
        "witnesses": report,
        "queries_sha256_le": hashlib.sha256(data).hexdigest() if sys.byteorder == "little" else None,
    }


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), sort_keys=True))
