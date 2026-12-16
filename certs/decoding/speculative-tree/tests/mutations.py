"""Compile single-site faults in memory, then replay valid certificates."""

from fractions import Fraction as F
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import attention_mutants
import records


def variants(sites):
    for original, substitutions in sites.items():
        for replacement in substitutions:
            yield original, replacement


def probability_edits():
    return variants({
        "min(1, a / b)": ("max(1, a / b)", "min(1, a)", "a / b", "min(1, a * b)"),
        "if b else 0": ("if b else 1",),
        "b * t for b, t": ("t for b, t", "b for b, t", "b * (1 - t) for b, t"),
        "zip(q, accept)": ("zip(p, accept)",),
        "beta = sum(joint)": ("beta = max(joint)", "beta = 1 - sum(joint)"),
        "abs(a - b)": ("a - b", "max(a - b, 0)", "abs(a + b)"),
        "in pairs) / 2": ("in pairs)",),
        "max(a - b, 0)": ("max(b - a, 0)", "a - b", "max(a, b)"),
        "z = sum(deficit)": ("z = max(deficit)",),
        "d / z if z": ("d if z", "d * z if z"),
        "else Fraction(0)": ("else Fraction(1)",),
        "m + (1 - beta) * r": ("m + beta * r", "m + r", "m + (1 - beta)"),
        "Fraction(k + 1)": ("Fraction(k)",),
        "a ** (k + 1)": ("a ** k", "a ** (k + 2)"),
        "/ (1 - a)": ("/ (1 + a)",),
        "couple(*pair).joint": ("couple(*pair).accept", "couple(*pair).marginal"),
        "out[i] = joint[token]": ("out[i] = joint[0]",),
    })


def allocation_edits():
    return variants({
        "reach = [Fraction(1)]": ("reach = [Fraction(0)]",),
        "reach[p] * masses[i]": ("masses[i]", "reach[p] + masses[i]",
                                 "reach[p] * masses[p]", "reach[i - 1] * masses[i]"),
        "tails = [Fraction(1)]": ("tails = [Fraction(0)]",),
        "masses[j] * tails[j]": ("tails[j]", "reach[j] * tails[j]", "masses[j]"),
        "costs[i]: (reach[i], 1 << i)": ("costs[i]: (masses[i], 1 << i)",
                                          "costs[i]: (reach[i], 1)", "0: (reach[i], 1 << i)"),
        "costs[i] <= budget": ("costs[i] < budget",),
        "if a + b > budget": ("if a + b >= budget", "if a > budget", "if 2 * a + b > budget"),
        "left + right, mask | sub": ("left, mask | sub", "left * right, mask | sub",
                                     "left + right, sub", "left + right, mask"),
        "gain > prev[0]": ("gain < prev[0]",),
        "bits < prev[1]": ("bits > prev[1]",),
        "(-t[0], t[1], t[2])": ("(t[0], t[1], t[2])", "(-t[0], -t[1], t[2])"),
        "if chosen >> i & 1": ("if chosen >> i",),
        "upper, left = Fraction(1), budget": ("upper, left = Fraction(0), budget",
                                              "upper, left = Fraction(1), spent"),
        "reverse=True": ("reverse=False",),
        "min(left, costs[i])": ("costs[i]", "min(left, 1)"),
        "reach[i] * take / costs[i]": ("reach[i] * take",),
        "left -= take": ("left += take",),
    })


def rounding_edits():
    return variants({
        "n.bit_length() - d.bit_length()": ("n.bit_length() - d.bit_length() + 1",),
        "(n << -e) < d": ("(n << -e) > d",),
        "precision - 1 - max": ("precision - max", "precision - 2 - max"),
        "max(e, -126)": ("max(e, -125)", "max(e, -127)"),
        "2 * remainder > d": ("remainder > d", "2 * remainder >= d", "2 * remainder < d"),
        "and units % 2": ("and not units % 2",),
        "units += 1": ("units += 2",),
        "Fraction(1, 10)": ("Fraction(1, 9)",),
        "range(10)": ("range(9)", "range(11)"),
        "rounded(total + x, precision)": ("total + x",),
        "str(1 - total)": ("str(total - 1)",),
    })


def probes(name, candidate, lines):
    """Use only valid cases. A defect must change a result or fail a check."""
    with patch.object(records, name, candidate):
        for line in lines:
            records.verify(line)
    if name == "yield_dp":
        # Same yield with several feasible choices exercises both tie breakers.
        for budget, expected in ((1, (0, 1)), (3, (0, 1, 2))):
            a = candidate.allocate([-1, 0, 0, 0], [1, F(1, 2), F(1, 2), 0], budget)
            if a.selected != expected:
                raise ArithmeticError("tie break")
    if name == "rounding":
        for p in (8, 24):
            for base, half in ((1, F(1, 2**p)), (0, F(1, 2**(126 + p)))):
                for units, nearest in ((1, 0), (2, 2), (3, 4)):
                    if candidate.rounded(base + units * half, p) != base + nearest * half:
                        raise ArithmeticError("incorrect tie")


def run(name, edits, lines):
    module = getattr(records, name)
    path = Path(module.__file__)
    source = path.read_text(encoding="utf-8")
    probes(name, module, lines)
    seen = set()
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError(f"missing or ambiguous site in {name}: {old}")
        changed = source.replace(old, new)
        if changed == source or changed in seen:
            raise RuntimeError("ineffective or duplicate edit")
        seen.add(changed)
        candidate = ModuleType(name)
        # Only the checked-in implementation and the literal edits above run.
        # Syntax errors, import failures and unexpected crashes fail the suite.
        exec(compile(changed, path.name, "exec"), candidate.__dict__)
        try:
            probes(name, candidate, lines)
        except (ValueError, ArithmeticError):
            continue
        raise RuntimeError(f"survivor in {name}: {old} -> {new}")
    return len(seen)


def main():
    groups = {
        "probability": (probability_edits(), ("coupling", "chain", "allocation")),
        "yield_dp": (allocation_edits(), ("allocation",)),
        "attention": (attention_mutants.edits(), ("attention", "obstruction")),
        "rounding": (rounding_edits(), ("obstruction",)),
    }
    with records.CORPUS.open("rb") as stream:
        rows = [(records.verify(line), line) for line in stream]
    counts = {}
    for name, (edits, kinds) in groups.items():
        counts[name] = run(name, edits, [line for k, line in rows if k in kinds])
    total = sum(counts.values())
    if total < 100:
        raise RuntimeError("insufficient mutants")
    print(f"mutants killed={total}/{total}", *(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
