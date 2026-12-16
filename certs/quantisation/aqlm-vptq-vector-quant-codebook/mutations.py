"""Inject single faults into computations and detached copies of valid proofs."""

from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import additive
import binary16
from verify import ROOT, SUITES, parse


def must_reject(label, check, data):
    try:
        check(data)
    except ValueError:
        return
    raise RuntimeError(f"surviving mutation: {label}")


def arithmetic_faults(clean):
    real_beam = additive.beam_search
    real_row = additive._row
    real_encode = binary16.encode

    # A mutant must finish generation and change its output. Neither an
    # exception in the generator nor rejection by a hash manifest is a kill.
    cases = [
        (additive, "bpw", lambda m, b, d, n, p: Q(m*b, d)),
        (additive, "beam_search", lambda w, books, width: real_beam(w, books, 1)),
        (additive, "_row", lambda m, k: real_row(1-m, k)),
        (binary16, "encode",
         lambda v: 0x3C01 if v == Q(2049, 2048) else real_encode(v)),
    ]
    for module, name, fault in cases:
        suite = module.__name__
        generate, check = SUITES[suite]
        with patch.object(module, name, fault):
            changed = generate()
        if changed == clean[suite]:
            raise RuntimeError(f"ineffective arithmetic fault: {name}")
        must_reject(name, check, changed)
    return len(cases)


def certificate_faults(clean):
    # Exercise the mathematical checkers directly, without byte comparisons.
    cases = [
        ("additive", ("storage", "layouts", 0, "total_bpw", 0), "2"),
        ("additive", ("crossover", "equal_at_groups"), 1036289),
        ("additive", ("additive", "vector_sha256"), "0"*64),
        ("additive", ("factorisation", "output_sha256"), "0"*64),
        ("additive", ("factorisation", "lookup_additions"), 65536),
        ("additive", ("greedy", "search", 0, "error"), "0"),
        ("additive", ("greedy", "search", 1, "pair"), [0, 1]),
        ("additive", ("collapse", "rounds", 1, "occupancies"), [1]*16),
        ("additive", ("collapse", "lost_bits_per_index"), 0),
        ("lattice", ("diagonal", "scalar_sse"), "0"),
        ("lattice", ("a2", "metric_vector_sse"), "0"),
        ("lattice", ("a2", "vector_sse"), "0"),
        ("lattice", ("d4", "centres"), 257),
        ("lattice", ("d4", "scalar_sse"), "0"),
        ("binary16", ("lut_drift", "stored_bits", 0, 0), 0x3C01),
        ("binary16", ("lut_drift", "accumulated_dot"), "1025/1024"),
        ("binary16", ("argmin_reversal", "rounded_pair"), [0, 0]),
        ("binary16", ("argmin_reversal", "exact_squared_errors", 0, 0), "1"),
    ]
    for suite, keys, replacement in cases:
        changed = deepcopy(clean[suite])
        parent = changed
        for key in keys[:-1]:
            parent = parent[key]
        if parent[keys[-1]] == replacement:
            raise RuntimeError(f"ineffective certificate mutation: {keys}")
        parent[keys[-1]] = replacement
        must_reject(keys, SUITES[suite][1], changed)
    return len(cases)


def main():
    clean = {}
    for suite, (_, check) in SUITES.items():
        clean[suite] = parse((ROOT / f"certificates/{suite}.json").read_bytes())
        check(clean[suite])
    arithmetic = arithmetic_faults(clean)
    fields = certificate_faults(clean)
    total = arithmetic + fields
    print(f"Python mutations killed: {total}/{total} "
          f"({arithmetic} arithmetic, {fields} certificate)")

    for invalid in (b'{"value":1.0}', b'{"value":NaN}', b'true\n',
                    b'{"key":1,"key":2}', b'{}\n\n'):
        must_reject("malformed proof", parse, invalid)


if __name__ == "__main__":
    main()
