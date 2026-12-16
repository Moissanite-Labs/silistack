"""Run single-edit source mutants of the rational coupling and tree algorithms."""

import json
import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import speculative_certs

# Every edit must have exactly one match in the pristine source.
COUPLING = (
    ("accept_inexact", "if type(value) not in (int, Fraction):", "if False:"),
    ("accept_negative", "if value < 0:", "if False:"),
    ("accept_unnormalized", "if sum(result, _ZERO) != 1:", "if False:"),
    ("double_tv", "in _pairs(p, q)), _ZERO) / 2", "in _pairs(p, q)), _ZERO)"),
    ("negative_row", "0 <= i < len(self.p)", "-1 <= i < len(self.p)"),
    ("invert_diagonal", "self.accepted[i] if i == j", "self.accepted[i] if i != j"),
    ("joint_counts_all", "self.q[j] - self.accepted[j]", "self.q[j]"),
    ("swapped_prices", "a * u + b * v", "a * v + b * u"),
    ("uncapped_ratio", "min(_ONE, a / b)", "a / b"),
    ("unsupported_accept", "if b else _ZERO", "if b else _ONE"),
    ("omit_proposal_weight", "b * rate for b, rate", "rate for b, rate"),
    ("reject_overlap", "rejection = _ONE - alpha", "rejection = alpha"),
    ("reverse_residual", "max(_ZERO, a - b)", "max(_ZERO, b - a)"),
    ("skip_normalization", "r / mass for r in raw", "r for r in raw"),
    ("target_fallback", "rejection * r for r in residual", "rejection * r for r in p"),
    ("unpriced_tie", "int(a <= b)", "int(a < b)"),
    ("wrong_column_price", "int(a > b)", "int(a < b)"),
    ("ignore_draft_size", "if len(q) != len(p):", "if False:"),
    ("unreachable_mass", "branches.append(zeros)", "branches.append(p)"),
    ("reuse_target", "couple(current, q)", "couple(p, q)"),
    ("unweighted_branch", "reach * a for a in step.accepted", "a for a in step.accepted"),
    ("reset_reach", "reach *= step.rejection", "reach = step.rejection"),
    ("condition_on_output", "current = step.residual", "current = step.output"),
    ("subtract_branch", "a + b for a, b in _pairs(accepted, branch)",
                        "a - b for a, b in _pairs(accepted, branch)"),
    ("exhausted_fallback", "fallback = tuple(reach * a for a in current) if current else zeros",
                           "fallback = tuple(reach * a for a in current) if current else p"),
    ("clamp_to_first", "truncated[:-1] + (truncated[-1] + hole,)",
                       "(truncated[0] + hole,) + truncated[1:]"),
    ("lower_flush_boundary", "2**14", "2**15"),
    ("accept_division_error", "rate = _ZERO", "rate = _ONE"),
    ("draft_fallback", "_pairs(c.accepted, c.p)", "_pairs(c.accepted, c.q)"),
    ("bias_recovery", "accepted.append(q * rate)", "accepted.append(q * rate**2)"),
)

TREE = (
    ("accept_boolean_depth", "type(n) is not int or n < 0", "n < 0"),
    ("accept_negative_depth", "type(n) is not int or n < 0", "type(n) is not int"),
    ("parse_text", "if type(x) not in (Fraction, int):", "if False:"),
    ("unrestricted_rate", "if not 0 <= a <= 1:", "if False:"),
    ("omit_bonus", "n = _natural(depth) + 1", "n = _natural(depth)"),
    ("perfect_extra", "Fraction(n) if a == 1", "Fraction(n + 1) if a == 1"),
    ("linear_tail", "1 - a**n", "1 - a * n"),
    ("wrong_geometric_sign", "/ (1 - a)", "/ (1 + a)"),
    ("sum_survivals", "x - y for x, y", "x + y for x, y"),
    ("lost_terminal", "self.survival[1:] + (0,)", "self.survival[1:] + (1,)"),
    ("skip_root", "sum(self.survival, Fraction())", "sum(self.survival[1:], Fraction())"),
    ("fixed_state", "return token", "return state"),
    ("ignore_start", "live = {start: _ONE}", "live = {0: _ONE}"),
    ("zero_survival", "survival = [_ONE]", "survival = [Fraction()]"),
    ("truncate_tree", "range(_natural(depth))", "range(_natural(depth) - 1)"),
    ("repeat_first_layer", "*policy(level, state)", "*policy(0, state)"),
    ("stop_on_accept", "mass * step.rejection", "mass * step.alpha"),
    ("zero_edges_only", "if prob:", "if not prob:"),
    ("merge_branches", "child = transition(level, state, branch, token)",
                       "child = transition(level, state, 0, token)"),
    ("overwrite_child", "children[child] += mass * prob", "children[child] = mass * prob"),
    ("omit_parent", "children[child] += mass * prob", "children[child] += prob"),
    ("negative_start", "_natural(start)", "_natural(0)"),
    ("allow_short_matrix", "len(matrix) != size or any", "len(matrix) != size and any"),
    ("extra_nodes", "k * (best.nodes + 1)", "k * (best.nodes + 2)"),
    ("subtract_gain", "best.expected + gain", "best.expected - gain"),
    ("charge_root", "1 + cost * nodes", "1 + cost * (nodes + 1)"),
    ("ignore_width", "if len(drafts) != k:", "if False:"),
    ("exclusive_width", "_natural(max_width) + 1", "_natural(max_width)"),
    ("wrong_gains", "law.survival[1:]", "law.survival[:-1]"),
    ("loose_cutoff", "ceiling.score <= best.score", "ceiling.score <= best.score + 1"),
    ("forget_rejections", "rejection *= step.rejection", "rejection = step.rejection"),
    ("stale_residual", "current = step.residual", "current = step.p"),
    ("off_by_one_gain", "alpha**d for d", "alpha**(d + 1) for d"),
    ("wrong_winner", "winners.append(candidate)", "winners.append(best)"),
)


def load(name, path, source):
    """Rebind imports for this run before compiling any dependent modules."""
    module = module_from_spec(spec_from_file_location(name, path))
    sys.modules[name] = module
    exec(compile(source, path, "exec"), vars(module))
    return module


class Result(unittest.TestResult):
    def addError(self, test, err):
        # Only explicit invariant violations count alongside failed comparisons.
        # In particular, divide-by-zero and indexing errors abort the campaign.
        if err[0] is ArithmeticError:
            self.addFailure(test, err)
        else:
            super().addError(test, err)


def run(sources, first):
    for name, text in sources.items():
        path = ROOT / "speculative_certs" / f"{name}.py"
        module = load(f"speculative_certs.{name}", path, text)
        setattr(speculative_certs, name, module)

    suite = unittest.TestSuite()
    for name in (first, "tree" if first == "coupling" else "coupling"):
        path = ROOT / "tests" / f"test_{name}.py"
        tests = load(f"test_{name}", path, path.read_text(encoding="utf-8"))
        cases = unittest.defaultTestLoader.loadTestsFromModule(tests)
        # Keep slow enumerations as a last line of defense.
        slow = {"test_all_bounded_candidates", "test_parallel_tuples", "test_transport_enumeration"}
        ordered = sorted((test for group in cases for test in group),
                         key=lambda test: test.id().split(".")[-1] in slow)
        if not ordered:
            raise RuntimeError(f"no tests found in {path.name}")
        suite.addTests(ordered)

    result = Result()
    result.failfast = True
    suite.run(result)
    if result.errors:
        raise RuntimeError(result.errors[0][1])
    if result.skipped or result.expectedFailures or result.unexpectedSuccesses:
        raise RuntimeError("incomplete test run")
    return result


def main():
    edits = {"coupling": COUPLING, "tree": TREE}
    sources = {m: (ROOT / "speculative_certs" / f"{m}.py").read_text(encoding="utf-8")
               for m in edits}
    baseline = run(sources, "coupling")
    if baseline.failures:
        raise RuntimeError(baseline.failures[0][1])
    kills, seen = {}, set()
    for module, changes in edits.items():
        for label, old, new in changes:
            name = f"{module}.{label}"
            original = sources[module]
            if original.count(old) != 1 or old == new or name in kills:
                raise RuntimeError(f"invalid edit {name}")
            mutant = original.replace(old, new)
            if mutant in seen:
                raise RuntimeError(f"duplicate mutant {name}")
            seen.add(mutant)
            result = run({**sources, module: mutant}, module)
            if not result.failures:
                raise RuntimeError(f"surviving mutant {name}")
            kills[name] = result.failures[0][0].id()
    print(json.dumps({"pristine_tests": baseline.testsRun, "mutants": len(seen),
                      "killed": len(kills), "kills": kills}, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
