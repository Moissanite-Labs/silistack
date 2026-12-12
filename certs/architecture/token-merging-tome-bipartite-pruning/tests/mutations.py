"""Semantic mutations. A broken import, syntax error or crash fails this test."""

import json
import struct
import subprocess
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

PROOFS = [
    ("dot * abs(dot)", "dot * dot"),
    ("reverse=True", "reverse=False"),
    ("best[:r]", "best[:r+1]"),
    ("0 <= r <= n // 2", "0 <= r <= (n+1) // 2"),
    ("len(a) == (n + 1) // 2", "len(a) == n // 2"),
    ("total = sum(sizes)", "total = len(sizes)"),
    ("Fraction((m - r)**2, m**2)", "Fraction(m - r, m)"),
    ("cost += len(ys)**2", "cost += m**2"),
    ("s * Fraction(e)", "Fraction(e)"),
    ("entries[a] if i == b", "entries[a] if i != b"),
    ("Fraction(sa * sb, sa + sb)", "Fraction(sa + sb, sa * sb)"),
    ("prune = sa * dist", "prune = sb * dist"),
    ("and s > 0", "and s >= 0"),
    ("error += sum(", "error = sum("),
]
ROUNDING = [
    ("round(value / unit)", "int(value / unit)"),
    ("inner * inner", "inner + inner"),
    ("11: 15", "11: 14"),
    ("(32, 61)", "(32, 60)"),
]
REPLAY = [
    ("order.setdefault(i, j)", "order[i] = j"),
    ("dot < 0", "dot > 0"),
    ("k % 2", "1 - k % 2"),
    ("b, 5*c, 2*d", "b, 3*c, 2*d"),
    ("Q(distance(raw[i], raw[j]), len(g))", "Q(distance(raw[i], raw[j]), n)"),
]
TABLES = [
    ("reverse=True", "reverse=False"),
    ("pruning += s *", "pruning += t *"),
    ("s[0] + s[1]", "s[0] + s[0]"),
    ("(p,), q)", "(p,), p)"),
    ("(n - r)**2", "n - r"),
    ("order[:r]", "order[:r+1]"),
]


def mutant(path, old, new):
    source = Path(path).read_text(encoding="utf-8")
    if source.count(old) != 1:
        raise RuntimeError(f"mutation anchor changed in {path}: {old}")
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), path, "exec"), space)
    return space


def source_tests(left, right, verify):
    count = 0
    for path, edits in (("proofs.py", PROOFS), ("precision.py", ROUNDING),
                        ("independent.py", REPLAY)):
        for old, new in edits:
            space = mutant(path, old, new)
            try:
                if path == "proofs.py":
                    space["invalid_cases"]()
                    verify(space["certify"](), right)
                elif path == "precision.py":
                    verify(left, space["certify"]())
                else:
                    space["verify"](left, right)
            except (ArithmeticError, ValueError) as error:
                if type(error) not in (ArithmeticError, ValueError):
                    raise
                count += 1
            else:
                raise RuntimeError(f"surviving source mutation {path}: {new}")
    return count


def table_tests(binary, tmp):
    # Replace the first 128 rows by genuine mutant predictions. Keep all
    # inputs and trailing rows in place and ask the native verifier to judge.
    sample = tmp / "mutated.bin"
    for old, new in TABLES:
        space = mutant("tables.py", old, new)
        table = bytearray(binary)
        try:
            columns = zip(*space["rows"](128))
        except ValueError as error:
            if str(error) not in ("proportional attention changed", "missing unweighted bias"):
                raise
            continue
        for j, col in enumerate(columns):
            offset = len(table) - (44-j)*65551*4
            struct.pack_into("<128I", table, offset, *col)
        sample.write_bytes(table)
        result = subprocess.run(["build/opt/verify", sample], capture_output=True, check=False)
        if result.returncode != 1 or not result.stderr.startswith(b"scalar mismatch:"):
            raise RuntimeError(f"table mutation {new} was not caught by recomputation")
    return len(TABLES)


def leaves(obj, path=()):
    if isinstance(obj, (dict, list)):
        for key in (obj if isinstance(obj, dict) else range(len(obj))):
            yield from leaves(obj[key], (*path, key))
    else:
        yield path, obj


def certificate_tests(documents, verify, binary, tmp):
    release = run_path("verify.py")
    fixture = tmp / "changed.json"
    originals = [release["encode"](doc) for doc in documents]
    for original in originals:
        fixture.write_bytes(original)
        release["file"](fixture, original, False)
    description = documents[2]
    offset = 8
    parts = []
    for name, size in (("reversal", 68), ("cascades", len(binary)-76-4099*32-65551*176),
                       ("scores", 4099*32), ("matching", 65551*176)):
        part = binary[offset:offset+size]
        parts.append({"name": name, "bytes": size, "sha256": sha256(part).hexdigest()})
        offset += size
    expected = {"format": "TOMEv1", "cascades": 256, "score_rows": 4099,
                "matching_rows": 65551, "invalid_rejected": 28, "byte_count": len(binary),
                "sha256": sha256(binary).hexdigest(), "sections": parts}
    if description != expected or binary[:8] != b"TOMEv1\r\n":
        raise RuntimeError("original table metadata")
    count = 0
    for path, value in leaves(documents):
        changed = deepcopy(documents)
        obj = changed
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = value + 1 if type(value) is int else "999"
        index = path[0]
        fixture.write_bytes(release["encode"](changed[index]))
        try:
            release["file"](fixture, originals[index], False)
        except ValueError:
            pass
        else:
            raise RuntimeError(f"canonical reader accepted change at {path}")
        if index < 2:
            changed[index] = json.loads(fixture.read_bytes())
            try:
                verify(*changed[:2])
            except ValueError:
                pass
            else:
                raise RuntimeError(f"independent replay accepted change at {path}")
        count += 1
    return count


def byte_tests(tmp):
    compare = run_path("verify.py")["file"]
    original = Path("SHA256SUMS").read_bytes()
    path = tmp / "SHA256SUMS"
    variants = [original[:-1], original + b"\n", b"0"*64 + original[64:]]
    for bad in variants:
        path.write_bytes(bad)
        try:
            compare(path, original, False)
        except ValueError:
            continue
        raise RuntimeError("manifest mutation accepted")
    return len(variants)


def main():
    docs = [json.loads(Path(f"certificates/{key}.json").read_bytes())
            for key in ("merging", "rounding", "tables")]
    verify = run_path("independent.py")["verify"]
    verify(*docs[:2])
    binary = Path("build/corpus.bin").read_bytes()
    with TemporaryDirectory(dir="build") as work:
        tmp = Path(work)
        n = source_tests(*docs[:2], verify) + table_tests(binary, tmp)
        m = certificate_tests(docs, verify, binary, tmp)
        k = byte_tests(tmp)
    print(f"Python source {n}/{n}, certificate fields {m}/{m}, manifest {k}/{k} killed")


if __name__ == "__main__":
    main()
