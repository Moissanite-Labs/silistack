"""Attention parity, cache compaction and contamination regressions."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import attention


def small_trees():
    """All parent assignments in topological order through five nodes."""
    for n in range(1, 6):
        for choices in product(*(range(i) for i in range(1, n))):
            yield [-1, *choices]


class AttentionTests(unittest.TestCase):
    def test_two_layers(self):
        # At slot 1 the first-layer weights are 3 and 7, so h1 = 2 + 17/10.
        self.assertEqual(attention.certify([-1, 0, 0], [0, 1, 0], [1, 3, 5]), {
            "outputs": ["4", "30661/4465", "4"],
            "kv": [["1", "1", "2", "2"], ["3", "2", "47/10", "37/10"],
                   ["2", "1", "3", "2"]],
            "continuations": ["4", "12993/2470", "4"],
            "leaves": [1, 2],
        })

    def test_every_small_tree(self):
        for parents in small_trees():
            with self.subTest(parents=parents):
                n = len(parents)
                masks = attention.ancestor_masks(parents)
                result = attention.certify(parents, list(range(n)), masks)
                self.assertEqual(len(result["outputs"]), n)
                self.assertEqual(len(result["continuations"]), n)
                self.assertTrue(all(result["continuations"]))
                self.assertEqual(set(result["leaves"]), set(range(n)) - set(parents))

    def test_branching_compaction(self):
        for parents in small_trees():
            n = len(parents)
            tokens = list(range(n))
            masks = attention.ancestor_masks(parents)
            slots, outputs = attention.tree_decode(parents, tokens, masks)
            for keep in range(1, 1 << n):
                active = [i for i in range(n) if keep >> i & 1]
                if any(parents[i] not in active for i in active if i):
                    with self.assertRaises(ValueError):
                        attention.rollback(parents, slots, keep)
                    continue
                new, retained = attention.rollback(parents, slots, keep)
                self.assertEqual(new, [-1] + [active.index(parents[i]) for i in active[1:]])
                smaller = attention.tree_decode(new, active, attention.ancestor_masks(new))
                self.assertEqual(retained, smaller[0])
                self.assertEqual(tuple(outputs[i] for i in active), smaller[1])
                self.assertTrue(all(row is slots[i] for row, i in zip(retained, active)))

    def test_multiword_mask(self):
        parents = [-1] + [0] * 64 + [64] * 64 + [128]
        masks = attention.ancestor_masks(parents)
        self.assertEqual(masks[129], 1 | 1 << 64 | 1 << 128 | 1 << 129)
        result = attention.certify(parents, list(range(130)), masks)
        self.assertEqual(len(result["leaves"]), 127)
        self.assertEqual(len(result["kv"]), 130)

    def test_long_rationals(self):
        parents = list(range(-1, 16))
        tokens = [2**89, *range(16)]
        slots, scores = attention.tree_decode(parents, tokens, attention.ancestor_masks(parents))
        self.assertEqual((slots, scores), attention.sequential_decode(tokens))
        self.assertTrue(all(type(v) is Fraction for row in slots for v in row))
        self.assertGreater(scores[-1].denominator.bit_length(), 128)

    def test_mask_faults_even_for_identical_tokens(self):
        parents = [-1, 0, 0, 2, 1, 1, 3]
        masks = attention.ancestor_masks(parents)
        for i in range(len(masks)):
            for bit in range(len(masks) + 1):
                broken = masks.copy()
                broken[i] ^= 1 << bit
                with self.assertRaises(ValueError):
                    attention.certify(parents, [0] * len(parents), broken)

    def test_invalid_inputs(self):
        for parents in ([], [0], [-1, -1], [-1, 1], [-1, 2, 0], [-1, False], [-1.0], None):
            with self.assertRaises(ValueError):
                attention.ancestor_masks(parents)
        for tokens in ([], [1, 2], [False], [1.0], ["0"], [-1], None):
            with self.assertRaises(ValueError):
                attention.certify([-1], tokens, [1])
        for masks in ([], [True], [1.0], [1, 2], [-1], None):
            with self.assertRaises(ValueError):
                attention.certify([-1], [0], masks)
        slots, _ = attention.sequential_decode([0])
        for keep in (True, -1, 0, 2, 3, None):
            with self.assertRaises(ValueError):
                attention.rollback([-1], slots, keep)
        for bad_slots in (None, (), [0], slots * 2):
            with self.assertRaises(ValueError):
                attention.rollback([-1], bad_slots, 1)

    def test_fault_detection(self):
        arguments = ([-1, 0, 0], [0, 1, 2], [1, 3, 5])
        slots, scores = attention.tree_decode(*arguments)
        faults = [
            ("tree_decode", (slots[::-1], scores)),
            ("tree_decode", (slots, scores[::-1])),
            ("rollback", ([-1], slots[1:2])),
            ("_resume", (slots[0], Fraction(-1))),
        ]
        for function, replacement in faults:
            with patch.object(attention, function, return_value=replacement):
                with self.assertRaises(ArithmeticError):
                    attention.certify(*arguments)

    def test_stale_sibling(self):
        self.assertEqual(attention.stale_witness(), {
            "masked": "4", "unmasked": "2714837/506610",
            "clean": "4", "stale": "1977121/399035",
        })


if __name__ == "__main__":
    unittest.main()
