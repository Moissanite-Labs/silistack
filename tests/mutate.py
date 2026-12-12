"""Every change must compile and trigger a normal, diagnostic rejection."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


PYTHON = {
    "oracle.py": (
        ("min(eligible)", "max(eligible)"),
        ("best, previous = min(edges)", "best, previous = max(edges)"),
        ("ways[i] for score", "1 for score"),
        ("reverse[::-1]", "reverse[:]"),
        ("or score < best:", "or score <= best:"),
        ("q % 2 == 1", "q % 2 == 0"),
        ("lengths[i] += 1", "lengths[i] += 2"),
        ("VOCAB[i] for i in ids", "VOCAB[i ^ 1] for i in ids"),
        ("(137, 71, 112,", "(138, 71, 112,"),
    ),
    "batch.py": (
        ("rank, start = min(options)", "rank, start = max(options)"),
        ("candidate <= score", "candidate < score"),
        ("alternative <= rounded_score", "alternative < rounded_score"),
        ("remainder > half", "remainder >= half"),
        ("count if candidate == score else 0", "0"),
        ("width << (3 * (end - 1))", "width << (2 * (end - 1))"),
        ("1 << boundary", "1 << (boundary + 1)"),
    ),
}

# Each edit changes a single claim in an otherwise canonical JSON document.
CLAIMS = (
    (("nonoptimal", "merge_steps", 0, "rank"), 1),
    (("nonoptimal", "greedy"), ["ab", "cd"]),
    (("append", 1, "greedy"), ["ab", "c"]),
    (("weighted", "parents", -1), 15),
    (("weighted", "prefix_ticks", 4), 259),
    (("tie", "optimal_path_counts", -1), 1),
    (("tie", "path"), ["aa", "a"]),
    (("overlap", "merge_steps", 0, "index"), 1),
    (("binary32", "binary32_hex", 2), "40000001"),
    (("binary32", "exact_penalty"), "0"),
    (("huffman", "kraft"), "511/512"),
    (("huffman", "lengths", 0), 8),
    (("fallback", "maximum"), 3),
    (("exhaustive", "valid"), 38654),
)

SIMD = (
    ("without(shr(bc, 1), m.ab)", "without(shl(bc, 1), m.ab)"),
    ("m.aa), 1, 6)", "m.aa), 1, 3)"),
    ("gt(alt, s->exact)", "gt(add(alt, splat(1)), s->exact)"),
    ("add(s->ways, prev.ways)", "prev.ways"),
    ("gt(approx, s->rounded)", "gt(add(approx, splat(1)), s->rounded)"),
    ("shl(top_b, 9)", "shl(top_b, 8)"),
    ("(unsigned)(count - row) : WIDTH", "(unsigned)(count - row - 1) : WIDTH"),
)
NATIVE = {
    "scalar": (
        ("candidate <= best->cost", "candidate < best->cost"),
        ("rounded <= best->rounded", "rounded < best->rounded"),
        ("candidate == best->cost ? best->ways : 0u", "0u"),
        ("(pairs << 1) & (pairs >> 1)", "(pairs << 1) & (pairs >> 2)"),
        ("actual += cost[rounded[i]]", "actual += cost[exact[i]]"),
        ("left << width[child]", "left << (width[child] + 1)"),
        ("*total -= 2u * cost[child]", "*total -= cost[child]"),
    ),
    "codes": (
        ("units += CAPACITY >> lengths[i]", "units += CAPACITY >> (lengths[i] - 1)"),
        ("codes[i] = next++", "codes[i] = (next++ ^ 1u)"),
        ("prefix + cost != r[13 + i]", "prefix + cost != r[13 + i - 1]"),
        ("n > 4 * count", "n > 3 * count"),
        ("ends ^= cut", "ends |= cut"),
    ),
    "cuts": (
        ("if (cost < best)", "if (cost <= best)"),
        ("ways += cost == best", "ways += cost >= best"),
    ),
    "avx2": SIMD,
    "avx512": SIMD,
}
ROWS = 65549
TABLE = Path("build/batch.bin")
LENGTHS = Path("certs/lengths.txt")
BUILDS = ("opt", "san")


def reject(command, reason, cwd=None):
    proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=60)
    if (proc.returncode != 1 or reason not in proc.stderr or
            any(x in proc.stderr for x in ("Traceback", "Sanitizer", "runtime error:"))):
        sys.exit(f"expected {reason!r} from {command}, received {proc.returncode}\n"
                 f"{proc.stdout}{proc.stderr}")


def edited(file, changes):
    source = Path(file).read_text(encoding="utf-8")
    for old, new in changes:
        if source.count(old) != 1 or old == new:
            sys.exit(f"stale mutation in {file} at {old!r}")
        yield source.replace(old, new)


def corrupted_table(tmp, original):
    bad = tmp / "batch.bin"
    for column in range(10, 27):
        changed = bytearray(original)
        offset = 4 * (column * ROWS + column)
        changed[offset] ^= 1
        bad.write_bytes(changed)
        yield bad


def python_tests(tmp, flags, table):
    command = [sys.executable, *flags]
    source = tmp / "changed.py"
    sources = certificates = invalid = 0
    for name, changes in PYTHON.items():
        reason = "oracle: " if name == "oracle.py" else "batch mismatch:"
        args = ["--check-table", TABLE] if name == "batch.py" else []
        subprocess.run([*command, name, *args], check=True, stdout=subprocess.DEVNULL)
        for mutant in edited(name, changes):
            compile(mutant, name, "exec")
            source.write_text(mutant, encoding="utf-8")
            reject([*command, source, *args], reason)
            sources += 1

    good = Path("certs/proofs.json").read_bytes()
    bad = tmp / "proofs.json"
    for path, replacement in CLAIMS:
        proof = json.loads(good)
        field = proof
        for key in path[:-1]:
            field = field[key]
        field[path[-1]] = replacement
        data = (json.dumps(proof, indent=2, sort_keys=True) + "\n").encode("ascii")
        if data == good:
            sys.exit(f"unchanged claim {path}")
        bad.write_bytes(data)
        reject([*command, "oracle.py", "--check", bad], "oracle: certificate mismatch")
        certificates += 1
    folder = tmp / "certs"
    folder.mkdir(exist_ok=True)
    (folder / "proofs.json").write_bytes(good)
    (folder / "lengths.txt").write_bytes(b"8" + LENGTHS.read_bytes()[1:])
    reject([*command, Path("oracle.py").resolve()], "oracle: codebook mismatch", tmp)
    certificates += 1
    report = json.loads(Path("certs/batch.json").read_bytes())
    report["columns"][13]["sha256"] = "0" * 64
    (folder / "batch.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                       encoding="ascii")
    reject([*command, Path("batch.py").resolve()], "batch mismatch: certificate mismatch", tmp)
    certificates += 1
    for data in (b"{", good + b"{}", b'{"tie":1,"tie":2}', b"null"):
        bad.write_bytes(data)
        reject([*command, "oracle.py", "--check", bad], "oracle: certificate mismatch")
        invalid += 1
    for file in corrupted_table(tmp, table):
        reject([*command, "batch.py", "--check-table", file], "batch mismatch: column")
        certificates += 1
    print(*flags, f"Python killed {sources}/{sources} source and "
          f"{certificates}/{certificates} certificate mutations, "
          f"rejected {invalid}/{invalid} malformed proofs", flush=True)


def both(*args, reason):
    for build in BUILDS:
        reject([f"build/{build}/verify", *args], "reject: " + reason)


def fixtures(tmp, table):
    bad = tmp / "bad.bin"
    tested = 0
    for build in BUILDS:
        subprocess.run([f"build/{build}/verify"], check=True, stdout=subprocess.DEVNULL)
    for file in corrupted_table(tmp, table):
        both(file, LENGTHS, reason="differing bits")
        tested += 1
    for data in (b"", table[:-1], table + b"\0"):
        bad.write_bytes(data)
        both(bad, LENGTHS, reason="table format")
        tested += 1
    for col, row, value in ((0, 0, 9), (0, 0, 0xffffffff), (1, 8, 1), (2, 0, 1),
                            (3, 0, 0), (7, 0, 1 << 25), (9, 0, 0xffffffff)):
        data = bytearray(table)
        struct.pack_into("<I", data, (col * ROWS + row) * 4, value)
        bad.write_bytes(data)
        both(bad, LENGTHS, reason="table format")
        tested += 1
    lengths = LENGTHS.read_bytes()
    swapped = bytearray(lengths)
    swapped[0], swapped[12] = swapped[12], swapped[0]
    for data in (lengths[:-1], lengths + b"\0", b"\0" + lengths[1:],
                 b":" + lengths[1:], b"8" + lengths[1:], lengths[:-2] + b"9\n", swapped):
        bad.write_bytes(data)
        both(TABLE, bad, reason="Huffman lengths")
        tested += 1
    print(f"Each native build rejected {tested}/{tested} invalid fixtures", flush=True)


def native_tests(tmp):
    total = 0
    for unit, changes in NATIVE.items():
        name = "simd" if unit.startswith("avx") else unit
        for mutant in edited(f"native/{name}.c", changes):
            (tmp / "mutant.c").write_text(mutant, encoding="utf-8")
            subprocess.run(["make", "-s", "variant", f"UNIT={unit}", f"WORK={tmp}"], check=True)
            for build in BUILDS:
                expected = {"avx2": "AVX2 row", "avx512": "AVX-512F row", "scalar": "scalar row",
                            "cuts": "reject: exhaustive paths", "codes": "reject: "}
                reject([tmp / build], expected[unit])
            total += 1
        print(f"{unit} killed {len(changes)}/{len(changes)} in both builds", flush=True)
    print(f"Native killed {total}/{total} optimised and {total}/{total} sanitised")


def main():
    table = TABLE.read_bytes()
    with tempfile.TemporaryDirectory(dir="build") as folder:
        tmp = Path(folder)
        for flags in (("-I", "-B"), ("-I", "-O", "-B"), ("-I", "-B", "-W", "error")):
            python_tests(tmp, flags, table)
        fixtures(tmp, table)
        native_tests(tmp)


if __name__ == "__main__":
    main()
