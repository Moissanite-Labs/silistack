"""Compile single-edit C mutants, then test them and corrupted files in isolation."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


# Each entry names the comparison that must detect the fault. An arbitrary
# failure (including a crash, a syntax error or a failed build) does not count.
C_FAULTS = {
    "masked": ("keep[i] ? z[i] : INT64_MIN", "keep[i] ? z[i] : 0"),
    "penalty": ("int64_t square = theta * theta", "int64_t square = 1"),
    "keep": ("product / den + (product % den != 0)", "product / den"),
    "lengths": ("running >= threshold", "running > threshold"),
    "scores": ("beam[b] + token[b * cols + v]", "beam[b] / 2 + token[b * cols + v]"),
    "indices": ("s[a] == s[b] && a > b", "s[a] == s[b] && a < b"),
}

PY_FAULTS = {
    "beam": [
        ("greedy rejected (capacity)", "active[:width]", "active[:width + 1]"),
        ("mixed_drop rejected (bad cut)",
         "ranked(options)[:width]", "sorted(options, key=raw)[:width]"),
        ("mixed_drop rejected (stop decision)",
         "best, horizon) >= 0", "best) >= 0"),
        ("dyadic rejected (log domain)",
         'w.bit_length() - weights[""].bit_length()', 'w.bit_length() + 1 - weights[""].bit_length()'),
    ],
    "sampling": [
        ("sampling row 2 rejected (keep)",
         "order = list(range(len(p)))", "order = list(reversed(range(len(p))))"),
        ("sampling row 29 rejected (keep)",
         "param * p[order[0]]", "param * p[order[0]] / 2"),
        ("sampling row 26 rejected (keep)",
         "mass >= param", "mass > param or param == 1 and mass == 1"),
        ("sampling row 454 rejected (after_op)",
         "x**2 for x in q", "x**3 for x in q"),
        ("sampling row 455 rejected (corrected)",
         "z * 2 if z < 0 else divided", "divided"),
        ("sampling row 458 rejected (rounded)",
         "round(x / step) * step", "x"),
    ],
}


def modify(source, edit):
    before, after = edit
    if source.count(before) != 1:
        raise ValueError(f"ambiguous mutation target {before!r}")
    return source.replace(before, after)


def rejected(command, reason):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if (result.returncode != 1 or reason not in result.stderr or
            "Sanitizer" in result.stderr or "runtime error:" in result.stderr):
        raise RuntimeError(f"expected rejection for {reason!r}, got "
                           f"{result.returncode} {result.stderr!r}")


def python_faults(tmp):
    mode = [sys.executable, "-I", "-B"]
    if sys.flags.optimize:
        mode.append("-O")
    if "error" in sys.warnoptions:
        mode += ["-W", "error"]
    script, data = tmp / "mutant.py", tmp / "mutant.jsonl"
    for name, edits in PY_FAULTS.items():
        original = Path(f"generate_{name}.py").read_text(encoding="utf-8")
        for reason, *edit in edits:
            script.write_text(modify(original, edit), encoding="utf-8")
            subprocess.run([*mode, script, data], check=True)
            rejected([*mode, f"verify_{name}.py", data], reason)


def corruptions():
    full = Path("data/native.jsonl").read_bytes()
    first, tail = full.split(b"\n", 1)
    for damaged in (b"", first, first + b"\n", b"\0" + full,
                    first.replace(b'"id":0', b'"id":0,"id":0') + b"\n" + tail,
                    first.replace(b'"id":0', b'"id":-0') + b"\n" + tail,
                    first.replace(b'"id":0', b'"id":false') + b"\n" + tail,
                    first.replace(b'"id":0', b'"id":9223372036854775808') + b"\n" + tail,
                    b"[" * 131072, tail):
        yield damaged, "rejected case"

    def changed(key, value):
        row = json.loads(first)
        row[key] = value
        return json.dumps(row, separators=(",", ":")).encode("ascii") + b"\n" + tail

    for key in ("keep", "masked", "penalty", "prefix", "lengths", "scores", "indices"):
        yield changed(key, [json.loads(first)[key][0] + 1]), f"({key})"
    for shape in ([1, 0, 0], [1, 1, 2], [9, 1, 1], [1, 129, 1], [-1, 1, 1]):
        yield changed("shape", shape), "(vector syntax or order)"
    for key, value in (("filter", [3037000500, 1, 1, 1]), ("filter", [1, 1, 1, 1]),
                       ("filter", [2, 1, 0, 1]), ("filter", [2, 2, 1, 1]),
                       ("filter", [2, 1, 2, 0]), ("filter", [2, -1, 2, 1]),
                       ("mass", [2]), ("mass", [0]), ("mass", [-1]),
                       ("repeated", [2]), ("repeated", [1]), ("logits", [2**62]),
                       ("beam", [1]), ("token", [1])):
        yield changed(key, value), "(domain or overflow)"
    record = json.loads(first)
    record.update(beam=[-1], token=[-(2**63)])
    yield json.dumps(record, separators=(",", ":")).encode("ascii") + b"\n" + tail, "(domain or overflow)"
    second = json.loads(tail.split(b"\n", 1)[0])
    second["mass"][:2] = [2**63 - 1, 1]
    yield first + b"\n" + json.dumps(second, separators=(",", ":")).encode("ascii") + b"\n", "(domain or overflow)"


def test(tmp):
    python_faults(tmp)
    for field in C_FAULTS:
        rejected([f"build/fault_{field}"], "mismatch in " + field)
    path = tmp / "corrupt.jsonl"
    count = 0
    for payload, expected in corruptions():
        path.write_bytes(payload)
        rejected(["build/sanitized", path], expected)
        count += 1
    print(f"source mutants killed python={sum(map(len, PY_FAULTS.values()))} "
          f"c={len(C_FAULTS)} native_corruptions_rejected={count}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--emit":
        code = Path("native/engine.c").read_text(encoding="utf-8")
        sys.stdout.write(modify(code, C_FAULTS[sys.argv[2]]))
    elif len(sys.argv) == 1:
        with TemporaryDirectory() as directory:
            test(Path(directory))
    else:
        sys.exit("usage: test_faults.py [--emit FIELD]")
