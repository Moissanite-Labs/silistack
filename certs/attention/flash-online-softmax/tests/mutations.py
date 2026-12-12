"""Single-site source mutants. Only distinct, incorrect observations count as kills."""

import sys
from fractions import Fraction as Q
from pathlib import Path
from types import ModuleType

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import online
from reference import reference


# Expected visible keys for j in [0, 11), including blocks intersecting the
# ends of the window and a sink prefix extending beyond the causal limit.
MASKS = (
    ({}, tuple(range(11))),
    (dict(query=-1), ()),
    (dict(query=0), (0,)),
    (dict(query=5), tuple(range(6))),
    (dict(query=8, window=3), (6, 7, 8)),
    (dict(query=8, window=3, sinks=2), (0, 1, 6, 7, 8)),
    (dict(query=1, window=1, sinks=4), (0, 1)),
    (dict(block_size=3, blocks=frozenset({0, 2})), (0, 1, 2, 6, 7, 8)),
    (dict(blocks=frozenset()), ()),
    (dict(query=9, window=5, sinks=3, block_size=2,
          blocks=frozenset({0, 2, 4, 5})), (0, 1, 5, 8, 9)),
)


def invalid_calls(api):
    """Probes whose contract is rejection, never a numerical result."""
    yield api.Mask, dict(query=False)
    yield api.Mask, dict(window=2)
    yield api.Mask, dict(query=1, window=0)
    yield api.Mask, dict(query=1, window=True)
    yield api.Mask, dict(sinks=-1)
    yield api.Mask, dict(sinks=False)
    yield api.Mask, dict(block_size=0)
    yield api.Mask, dict(block_size=True)
    yield api.Mask, dict(blocks={1})
    yield api.Mask, dict(blocks=frozenset({-1}))
    yield api.Mask, dict(blocks=frozenset({True}))
    yield api.identity, dict(d=0)
    yield api.identity, dict(d=True)
    yield api.merge, dict(a=api.identity(1), b=api.identity(2))
    yield api.merge, dict(a=api.identity(1), b=api.identity(1), base=1)
    yield api.merge, dict(a=api.identity(1), b=api.identity(1), base=2.0)
    yield api.reduce_tiles, dict(states=[api.identity(1)], tree="unknown")


def observations(api=None):
    """Use the flat oracle for expectations and each mutant for actual results."""
    for func, kwargs in invalid_calls(api or online):
        if api is None:
            yield False
            continue
        try:
            func(**kwargs)
        except ValueError:
            yield False
        else:
            yield True

    for fields, keys in MASKS:
        if api is None:
            yield keys
        else:
            mask = api.Mask(**fields)
            yield tuple(j for j in range(11) if mask.allows(j))

    logits = (2, -4, 5, 0, 3, -2, 5, 1, 4, 7, -3)
    values = tuple((Q(j - 3, 5), Q((-1)**j, j + 1), Q(2 * j - 1))
                   for j in range(len(logits)))
    grad = (Q(-3, 2), Q(1, 3), Q(2, 7))
    for index, base, shift in ((0, Q(2), Q(0)), (5, Q(3, 2), Q(-4, 3)),
                               (9, Q(7, 3), Q(13, 5))):
        scores = tuple(x + shift for x in logits)
        mask = (api or online).Mask(**MASKS[index][0])
        ref = reference(scores, values, mask, grad, base)
        if api is None:
            yield from (ref[:3],) * 3  # Whole tile, linear fold, split tree
            yield ref.output
            yield ref[4:]
        else:
            yield api.tile(scores, values, mask, 0, len(scores), base)
            for tree in ("linear", "split"):
                yield api.forward(scores, values, mask, (2, 1, 3), tree, base)
            # Probe backward from a known valid state even when the mutant
            # discards every tile or spoils a forward denominator.
            state = api.State(*ref[:3])
            yield api.normalize(state)
            yield api.backward(scores, values, mask, state, grad, base)


# Each key must occur exactly once in online.py. Each replacement models
# one fault, with no edits to the independent reference or to input rows.
EDITS = {
    # Type, range and shape validation.
    "type(self.query) is not int": ("not isinstance(self.query, int)",),
    "self.query is None or type(self.window)": ("type(self.window)",),
    "type(self.window) is not int": ("not isinstance(self.window, int)",),
    "self.window < 1": ("self.window < 0",),
    "type(self.sinks) is not int": ("not isinstance(self.sinks, int)",),
    "self.sinks < 0": ("self.sinks < -1",),
    "type(self.block_size) is not int": ("not isinstance(self.block_size, int)",),
    "self.block_size < 1": ("self.block_size < 0",),
    "type(self.blocks) is not frozenset": ("type(self.blocks) not in (frozenset, set)",),
    "type(k) is not int": ("not isinstance(k, int)",),
    "or k < 0": ("or k < -1",),
    "type(d) is not int": ("not isinstance(d, int)",),
    "or d < 1": ("or d < 0",),
    "len(a.o) != len(b.o)": ("len(a.o) > len(b.o)",),
    "if base <= 1:": ("if base < 1:",),
    "if type(x) not in (int, Q)": ("if type(x) not in (int, Q, float)",),
    'if tree != "split":': ('if tree == "":',),

    # Mask intersections, boundary errors and key-to-block mapping.
    "j > self.query": (
        "j >= self.query", "j > self.query + 1", "j == self.query",
        "j < self.query", "j > self.query and j >= self.sinks", "False",
    ),
    "j >= self.sinks": ("j > self.sinks", "j < self.sinks", "True"),
    "j <= self.query - self.window": (
        "j < self.query - self.window", "j <= self.query - self.window + 1",
        "j >= self.query - self.window", "j <= self.query + self.window", "False",
    ),
    "j // self.block_size in self.blocks": (
        "j in self.blocks", "j % self.block_size in self.blocks",
        "(j + 1) // self.block_size in self.blocks",
        "j // self.block_size not in self.blocks", "True",
    ),

    # Common exponent convention and rescaling of each merge operand.
    "base ** gap.numerator": (
        "base ** -gap.numerator", "base ** (gap.numerator - 1)",
        "base ** (gap.numerator + 1)", "Q(2) ** gap.numerator", "Q(1)",
    ),
    "max(a.m, b.m)": ("min(a.m, b.m)", "a.m", "b.m"),
    "_scale(base, a.m - m)": (
        "_scale(base, m - a.m)", "_scale(base, b.m - m)", "Q(1)",
        "_scale(base, a.m - b.m)", "_scale(Q(2), a.m - m)",
    ),
    "_scale(base, b.m - m)": (
        "_scale(base, m - b.m)", "_scale(base, a.m - m)", "Q(1)",
        "_scale(base, b.m - a.m)", "_scale(Q(2), b.m - m)",
    ),
    "a.ell * left + b.ell * right": (
        "a.ell + b.ell", "a.ell + b.ell * right", "a.ell * left + b.ell",
        "(a.ell * left + b.ell * right) / 2", "a.ell * right + b.ell * left",
        "a.ell * left", "b.ell * right", "a.ell * left + right",
    ),
    "x * left + y * right": (
        "x + y", "x + y * right", "x * left + y",
        "x * left - y * right", "x * right + y * left",
        "x * left", "y * right", "x * left + y * right * b.ell",
    ),

    # Tile boundaries, weights and vector lanes.
    "range(start, stop)": ("range(0, stop)", "range(start + 1, stop)", "range(start, stop - 1)"),
    "if mask.allows(j)]": ("if mask.allows(j - start)]", "if True]"),
    "max(Q(scores[j]) for j in active)": (
        "min(Q(scores[j]) for j in active)", "Q(scores[active[0]])",
        "Q(scores[active[-1]])", "max(map(Q, scores))",
    ),
    "_scale(base, scores[j] - m)": (
        "_scale(base, m - scores[j])", "_scale(Q(2), scores[j] - m)",
        "_scale(base, scores[j - 1] - m)", "Q(1)",
    ),
    "ell += weight": ("ell = weight", "ell += 1", "ell += weight * weight"),
    "o[k] += weight * values[j][k]": (
        "o[k] = weight * values[j][k]", "o[k] += values[j][k]",
        "o[k] += weight * values[j][k - 1]", "o[k] += weight * values[j - 1][k]",
        "o[k] += ell * values[j][k]", "o[k] -= weight * values[j][k]",
    ),

    # Dropped, duplicated, misaligned or incorrectly scaled partial sums.
    "merge(out, state, base)": ("merge(out, state)", "out", "state"),
    "merge(level[j], level[j + 1], base)": (
        "merge(level[j], level[j + 1])", "merge(level[j], level[j], base)",
        "merge(level[j - 1], level[j + 1], base)", "level[j + 1]",
    ),
    "pairs.append(level[-1])": ("pass", "pairs.append(level[0])", "pairs.append(level[-2])"),

    # Normalization, dot products, probability recovery and Jacobian.
    "x / mass for x": ("x for x", "x * mass for x", "abs(x) / mass for x"),
    "a * b for a, b": ("a + b for a, b", "abs(a * b) for a, b", "a * a for a, b"),
    "_dot(grad, normalize(state))": (
        "_dot(grad, state.o)", "sum(grad, Q(0))", "Q(0)",
        "-_dot(grad, normalize(state))",
    ),
    "_scale(base, s - state.m) / state.ell": (
        "_scale(base, state.m - s) / state.ell", "_scale(base, s - state.m)",
        "_scale(Q(2), s - state.m) / state.ell", "Q(1) / state.ell",
    ),
    "if mask.allows(j) else Q(0)": ("if mask.allows(j) else Q(1)", ""),
    "_dot(row, grad)": ("_dot(row, grad[::-1])", "_dot(row, state.o)", "_dot(row, row)"),
    "prob * (g - D)": (
        "prob * (g + D)", "prob * g - D", "prob * g", "g - D",
        "prob * (D - g)", "prob * prob * (g - D)", "prob * (g - prob * D)",
    ),
}


def variants(source):
    for before, replacements in EDITS.items():
        if source.count(before) != 1:
            raise ValueError(f"expected a unique mutation site for {before!r}")
        for after in replacements:
            yield f"{before!r} -> {after!r}", source.replace(before, after)


def run():
    expected = tuple(observations())
    if tuple(observations(online)) != expected:
        raise RuntimeError("unmodified implementation failed the controls")
    source = (SRC / "online.py").read_text(encoding="utf-8")
    killed = {}
    for label, mutant in variants(source):
        # Load only this repository's source with one fixed edit. Compilation
        # errors and exceptions in the mutant fail the suite.
        module = ModuleType("_mutant")
        sys.modules[module.__name__] = module
        try:
            exec(compile(mutant, "<mutant>", "exec"), module.__dict__)
            result = tuple(observations(module))
        except Exception as exc:
            raise RuntimeError(f"failed to evaluate mutant: {label}") from exc
        finally:
            del sys.modules[module.__name__]
        if result == expected:
            raise RuntimeError(f"survived: {label}")
        if result in killed:
            raise RuntimeError(f"duplicate behavior: {label} and {killed[result]}")
        killed[result] = label
    if len(killed) < 100:
        raise RuntimeError("too few distinct mutants")
    print(f"source mutations={len(killed)} killed={len(killed)} survivors=0")


if __name__ == "__main__":
    run()
