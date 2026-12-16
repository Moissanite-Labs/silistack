"""Kill behavioral source mutants and challenge both certificate readers."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import certify
import microscale


def corruptions(payload):
    """Spread edits over both signs, including the endpoints of each format."""
    rows = payload.decode("ascii").splitlines(keepends=True)
    groups = {}
    offset = 0
    for row in rows:
        tag, name, *fields = row.strip().split("\t")
        if tag == "C" and fields[1] in ("inf", "nan"):
            replacement = f"C\t{name}\t{fields[0]}\tnormal\t1\t0\n"
            yield offset, len(row), replacement
        else:
            groups.setdefault((tag, name), []).append((offset, row))
        offset += len(row)

    for group in groups.values():
        for j in range(8):
            start, row = group[j * (len(group) - 1) // 7]
            tag, name, *fields = row.strip().split("\t")
            if tag == "C":
                code, kind, mantissa, power = fields
                changes = [
                    (str(int(code) ^ 1), kind, mantissa, power),
                    (code, "normal" if kind != "normal" else "subnormal", mantissa, power),
                    (code, kind, int(mantissa) + 1, power),
                    (code, kind, mantissa, int(power) + 1),
                    ("0" + code, kind, mantissa, power),
                ]
            else:
                near, far, mantissa, power, even, p, q = fields
                odd = far if even == near else near
                changes = [
                    (far, far, mantissa, power, even, p, q),
                    (near, near, mantissa, power, even, p, q),
                    (near, far, int(mantissa) + 2, power, even, p, q),
                    (near, far, mantissa, int(power) + 1, even, p, q),
                    (near, far, mantissa, power, odd, p, q),
                    (near, far, mantissa, power, even, int(p) + 1, q),
                    (near, far, mantissa, power, even, p, int(q) - 1),
                    (near, far, mantissa, power, even, 2 * int(p), 2 * int(q)),
                ]
            for change in changes:
                yield start, len(row), "\t".join((tag, name, *map(str, change))) + "\n"

    yield 0, 0, rows[0]
    yield 0, len(rows[0]) + len(rows[1]), rows[1] + rows[0]
    yield len(payload) - 1, 1, ""
    yield len(payload), 0, "\n"
    yield 1, 1, "\0"


def block_edits(payload):
    """Change scale, encoded scale, interior element, final lane or squared error."""
    groups = {}
    offset = 0
    for row in payload.decode("ascii").splitlines(keepends=True):
        tag, name, scale, packed, error = row.strip().split("\t")
        groups.setdefault(name, []).append((offset, len(row), scale, packed, int(error)))
        offset += len(row)
    for name, group in groups.items():
        for index in (0, len(group) // 2, -1):
            start, length, scale, packed, error = group[index]
            prefix = f"B\t{name}\t"
            yield start, length, f"{prefix}255\t{packed}\t{error}\n"
            yield start, length, f"{prefix}{scale}\t{packed}\t{error + 1}\n"
            for pos in (0, len(packed) // 2, len(packed) - 1):
                altered = packed[:pos] + format(int(packed[pos], 16) ^ 1, "x") + packed[pos + 1:]
                yield start, length, f"{prefix}{scale}\t{altered}\t{error}\n"


def check_corruptions(filename, validator, edits, count):
    path = ROOT / "data" / filename
    payload = path.read_bytes()
    command = [ROOT / "build/verify"]
    if filename == "blocks.tsv":
        command.append(ROOT / "data/lattice.tsv")
    validator(payload)
    subprocess.run([*command, path], check=True, stdout=subprocess.PIPE)

    seen = set()
    with TemporaryDirectory(dir=ROOT / "build") as temp:
        path = Path(temp) / "case.tsv"
        for start, size, replacement in edits(payload):
            bad = payload[:start] + replacement.encode("ascii") + payload[start + size:]
            key = sha256(bad).digest()
            if key in seen or bad == payload:
                raise RuntimeError(f"Duplicate or empty edit at byte {start}")
            seen.add(key)
            try:
                validator(bad)
            except ValueError:
                pass
            else:
                raise RuntimeError(f"Python accepted edit at byte {start}: {replacement!r}")
            path.write_bytes(bad)
            result = subprocess.run([*command, path], capture_output=True)
            if result.returncode != 1:
                raise RuntimeError(
                    f"C returned {result.returncode} at byte {start}: {replacement!r}, "
                    f"stderr={result.stderr!r}"
                )
    if len(seen) != count:
        raise RuntimeError(f"Expected {count} corruptions, got {len(seen)}")
    return len(seen)


# One replacement per mutant. The format guard keeps a fault local to the
# affected format even when several encoders share the same expression.
SIGNED = ("E2M1", "E2M3", "E3M2", "E4M3", "E5M2")
FORMATS = SIGNED + ("E8M0",)
BLOCKS = ("MXFP4", "NVFP4")
RULES = (
    (FORMATS, "rne", "hi if lo & 1 else lo",
     ("hi", "lo", "lo if lo & 1 else hi", "hi if lo & 2 else lo")),
    (FORMATS, "rne", "hi if 2 * p > 1 else lo",
     ("hi", "lo", "hi if 2 * p < 1 else lo")),
    (FORMATS, "rne", "mask | last", ("mask | (last - 1)",)),
    (FORMATS, "sr", "mask | lo, mask | hi, probability",
     ("mask | hi, mask | lo, probability", "mask | lo, mask | lo, probability",
      "mask | hi, mask | hi, probability")),
    (FORMATS, "sr", "(y - v[lo]) / (v[hi] - v[lo])",
     ("(v[hi] - y) / (v[hi] - v[lo])", "y - v[lo]", "(y - v[lo]) / v[hi]")),
    (SIGNED, "parts", "sign * (unit + tail)",
     ("sign * tail", "unit + tail", "sign * (unit - tail)")),
    (SIGNED, "parts", "1 - self.bias - self.mbits", ("-self.bias - self.mbits",)),
    (SIGNED, "parts", "field - self.bias - self.mbits", ("field - self.bias",)),
    (("E4M3",), "parts", "mag == 127", ("mag > 127",)),
    (("E5M2",), "parts", "field == 31", ("field > 31",)),
    (("E8M0",), "parts", "code == 255", ("code > 255",)),
    (("E8M0",), "parts", "code - self.bias", ("code - 128",)),
    (BLOCKS, "encode", "peak / self.element.values[-1]", ("peak / self.element.values[-2]",)),
    (BLOCKS, "encode", "x / scale", ("x * scale",)),
    (BLOCKS, "encode", 'word.to_bytes(self.size * width // 8, "little")',
     ('word.to_bytes(self.size * width // 8, "big")',)),
    (BLOCKS, "decode", "scale * self.element.decode((word >> (width * i)) & mask)",
     ("self.element.decode((word >> (width * i)) & mask) / scale",)),
    (BLOCKS, "decode", "word >> (width * i)", ("word >> (width * (self.size - 1 - i))",)),
    ((None,), "hadamard", "a + b, a - b", ("a + b, b - a", "a - b, a + b")),
)


def probes():
    """Use the C-verified rows as the oracle for the affected operations."""
    tests = {}
    values = {}
    for line in certify.lattice().decode("ascii").splitlines():
        tag, name, *fields = line.split("\t")
        if tag == "C":
            code, kind, m, e = fields
            parts = kind, int(m), int(e)
            tests.setdefault((name, "parts"), []).append((int(code), parts))
            if kind in ("zero", "normal", "subnormal"):
                values[name, int(code)] = int(m) * Fraction(2) ** int(e)
        else:
            lo, hi, m, e, even, p, q = map(int, fields)
            a, b = values[name, lo], values[name, hi]
            weight = Fraction(p, q)
            x = a + weight * (b - a)
            tests.setdefault((name, "sr"), []).append((x, (lo, hi, weight)))
            tests.setdefault((name, "rne"), []).extend([
                (m * Fraction(2) ** e, even), (x, lo), (a + b - x, hi)
            ])
    for name in FORMATS:
        peak, code = max((v, c) for (f, c), v in values.items() if f == name)
        tests[name, "rne"].append((2 * peak, code))

    # Immediately on either side of the first scale change above unit scale.
    for name, length, prefix, decoded in (
        ("MXFP4", 32, "80 d5 81", (6, -6, 1, 0)),
        ("NVFP4", 16, "39 f7 81", (Fraction(27, 4), Fraction(-27, 4), Fraction(9, 16), 0)),
    ):
        zeros = (0,) * (length - 4)
        rest = (-6, Fraction(3, 4), Fraction(-1, 4)) + zeros
        tail = bytes(len(zeros) // 2)
        block = bytes.fromhex(prefix) + tail
        one = 127 if name == "MXFP4" else 56
        tests[name, "encode"] = [
            ((6,) + rest, bytes([one, 0xf7, 0x82]) + tail),
            ((6 + Fraction(1, 128),) + rest, block),
        ]
        tests[name, "decode"] = [(block, decoded + zeros)]
    tests[None, "hadamard"] = [((1, 2, 4, 8), (15, -5, -9, 3))]
    return tests


def observe(module, name, method, samples):
    receiver = module if name is None else getattr(module, name)
    operation = getattr(receiver, method)
    return tuple(operation(x) for x, _ in samples)


def check_mutations():
    tests = probes()
    expected = {}
    for (name, method), samples in tests.items():
        expected[name, method] = tuple(y for _, y in samples)
        if observe(microscale, name, method, samples) != expected[name, method]:
            raise RuntimeError(f"Unmodified {name} {method} failed baseline probes")

    source = (ROOT / "src/microscale.py").read_text(encoding="utf-8")
    signatures = set()
    for names, method, old, alternatives in RULES:
        if source.count(old) != 1:
            raise RuntimeError(f"Mutation site missing or ambiguous: {old}")
        for name in names:
            for new in alternatives:
                edit = new if name is None else f"(({new}) if self.name == {name!r} else ({old}))"
                code = compile(source.replace(old, edit), "<mutant>", "exec")
                mutant = ModuleType("_mutant")
                sys.modules[mutant.__name__] = mutant
                try:
                    exec(code, vars(mutant))
                    actual = observe(mutant, name, method, tests[name, method])
                finally:
                    del sys.modules[mutant.__name__]
                # Compilation errors, exceptions, and duplicate behaviors fail the suite.
                if actual == expected[name, method]:
                    raise RuntimeError(f"Surviving mutant {name}: {old} -> {new}")
                signature = name, method, actual
                if signature in signatures:
                    raise RuntimeError(f"Duplicate behavior {name}: {old} -> {new}")
                signatures.add(signature)
    if len(signatures) != 125:
        raise RuntimeError(f"Expected 125 distinct mutants, got {len(signatures)}")
    return len(signatures)


if __name__ == "__main__":
    subprocess.run(["make", "-s", "build/verify"], cwd=ROOT, check=True, stdout=subprocess.PIPE)
    rejected = check_corruptions("lattice.tsv", certify.validate_lattice, corruptions, 640)
    rejected += check_corruptions("blocks.tsv", certify.validate_blocks, block_edits, 90)
    killed = check_mutations()
    print(f"mutants killed {killed}/{killed}, corruptions rejected by both readers {rejected}/{rejected}")
