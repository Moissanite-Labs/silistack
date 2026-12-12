"""Independent checks on capacities, costs, gradients and action semantics."""

import sys
import unittest
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import revolve


def shortest_path(length, slots):
    """Tiny 0-1 search over saved sets, with arbitrary release and restore order."""
    queue = deque([(0, length - 1, 0, frozenset([0]))])
    seen = set()
    while queue:
        cost, target, cursor, saved = queue.popleft()
        if target < 0:
            return cost
        key = target, cursor, saved
        if key in seen:
            continue
        seen.add(key)
        # Advances cost one. All other edges, including turns, are free.
        if 0 <= cursor < target:
            queue.append((cost + 1, target, cursor + 1, saved))
        if cursor == target:
            queue.appendleft((cost, target - 1, -1, saved - {target}))
        if cursor >= 0 and cursor not in saved and len(saved) < slots:
            queue.appendleft((cost, target, cursor, saved | {cursor}))
        for i in saved:
            queue.appendleft((cost, target, i, saved))
            if i > 0:
                queue.appendleft((cost, target, cursor, saved - {i}))
    raise ArithmeticError("no valid schedule")


class RevolveTests(unittest.TestCase):
    def test_small_state_spaces(self):
        for length in range(1, 10):
            for slots in range(1, 5):
                self.assertEqual(shortest_path(length, slots), revolve.minimum(length, slots))

    def test_capacity_boundaries(self):
        for slots in range(1, 9):
            for t in range(128):
                cap = revolve.beta(slots, t)
                self.assertEqual(revolve.level(cap, slots), t)
                self.assertEqual(revolve.level(cap + 1, slots), t + 1)
                if cap <= 128:
                    self.assertEqual(revolve.exhaustive(cap, slots)[1], t)
                    self.assertEqual(revolve.exhaustive(cap + 1, slots)[1], t + 1)
                if t and slots > 1:
                    self.assertEqual(
                        cap, revolve.beta(slots, t - 1) + revolve.beta(slots - 1, t)
                    )

    def test_all_lengths_and_budgets(self):
        cases = list(revolve.records())
        self.assertEqual(len(cases), 1025)
        grid = {(r["length"], r["slots"]) for r in cases if r["kind"] == "revolve"}
        self.assertEqual(grid, {(n, s) for n in range(1, 129) for s in range(1, 9)})
        for s in range(1, 9):
            total = 0
            for n in range(1, 129):
                cost, limit = revolve.exhaustive(n, s)
                total += limit
                self.assertEqual(cost, total)
                self.assertEqual(revolve.minimum(n, s), total)
                if n > 1 and s > 1:
                    k = revolve.split(n, s)
                    self.assertLessEqual(k, revolve.beta(s, limit - 1))
                    self.assertLessEqual(n - k, revolve.beta(s - 1, limit))

    def test_one_slot(self):
        for n in (1, 2, 9, 128):
            result = revolve.replay(n, 1, revolve.schedule(n, 1))
            self.assertEqual(result.per_step, tuple(reversed(range(n))))
            self.assertEqual(result.extra, n * (n - 1) // 2)
            self.assertEqual(result.peak, 1)

    def test_explicit_actions(self):
        self.assertEqual(list(revolve.schedule(2, 2)), [
            ("save", 0), ("advance", 1), ("save", 1), ("turn", 1),
            ("drop", 1), ("restore", 0), ("turn", 0), ("drop", 0),
        ])

    def test_gradients_against_forward_tangents(self):
        x, tangent_x, tangent_p = 2, 1, 0
        for i in range(128):
            sign = (1, -1, 1)[i % 3]
            tangent_x *= sign * 2 * x
            tangent_p = sign * (2 * x * tangent_p - 1)
            x = sign * (x * x - 7)
            expected = x, tangent_x, tangent_p
            self.assertEqual(revolve.full_tape(i + 1), expected)
            s = i % 8 + 1
            actual = revolve.replay(i + 1, s, revolve.schedule(i + 1, s))
            self.assertEqual(actual[:3], expected)

    def test_uniform_blocks(self):
        for width in range(1, 9):
            n = width**2
            fixed = revolve.replay(n, width, revolve.uniform(n))
            subtotal = sum(revolve.exhaustive(width, s)[0] for s in range(1, width + 1))
            self.assertEqual(fixed.extra, n - width + subtotal)
            self.assertEqual(fixed.peak, width)
            self.assertEqual(fixed[:3], revolve.full_tape(n))
        self.assertEqual((fixed.extra, fixed.t), (150, 7))
        self.assertEqual(revolve.exhaustive(64, 8), (137, 3))

    def test_invalid_arguments(self):
        for invalid in (True, 0, -1, 1.25, "1"):
            for operation in (revolve.minimum, revolve.exhaustive, revolve.level, revolve.split):
                with self.assertRaises(ValueError):
                    operation(invalid, 1)
                with self.assertRaises(ValueError):
                    operation(1, invalid)
            with self.assertRaises(ValueError):
                list(revolve.schedule(invalid, 1))
        for invalid in (-1, False, 0.5):
            with self.assertRaises(ValueError):
                revolve.beta(1, invalid)
        with self.assertRaises(ValueError):
            list(revolve.uniform(12))
        with self.assertRaises(ValueError):
            revolve.split(4, 1)

    def test_invalid_traces(self):
        valid = list(revolve.schedule(2, 2))
        with self.assertRaises(ValueError):
            revolve.replay(2, 1, valid)
        for trace in (
            [], valid[1:], valid[:-1], valid + [("save", 0)],
            [("save", 0), ("drop", 0)], [("save", 0), ("turn", 0)],
            [("save", 0), ("turn", 1)], [("save", 0), ("advance", 0)],
            [("save", 0), ("save", 1)], [("save", 0), ("restore", 1)],
            [("save", 0), ("unknown", 1)], [("save", False)], [("save", -1)],
        ):
            with self.assertRaises(ValueError):
                revolve.replay(2, 2, trace)


if __name__ == "__main__":
    unittest.main()
