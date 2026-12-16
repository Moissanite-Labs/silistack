"""Small exact checks, including all ordered partitions and binary groupings."""

import sys
import unittest
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from online import Mask, State, backward, forward, identity, merge, normalize, reduce_tiles, tile
from reference import reference


class Algebra(unittest.TestCase):
    def test_partitions_and_trees(self):
        scores = (5, -2, 1, 1, 4, -4, 5)
        values = tuple((j - 2, Q((-1)**j, j + 2)) for j in range(7))
        for base, mask in ((2, Mask()), (Q(19, 7), Mask(5, 3, 1)),
                           (Q(3, 2), Mask(block_size=2, blocks=frozenset({0, 3}))),
                           (4, Mask(-1))):
            @lru_cache(None)
            def trees(lo, hi):
                # A leaf spans this entire interval. Every non-leaf has a unique cut.
                states = [tile(scores, values, mask, lo, hi, base)]
                for cut in range(lo + 1, hi):
                    for left in trees(lo, cut):
                        for right in trees(cut, hi):
                            states.append(merge(left, right, base))
                return states

            ref = reference(scores, values, mask, (1, 1), base)
            roots = trees(0, len(scores))
            self.assertEqual(len(roots), 731)
            for root in roots:
                self.assertEqual(root, ref[:3])

    def test_rescale_by_hand(self):
        a = tile((2, 1), ((-3, 4), (1, 2)), Mask(), 0, 2)
        b = tile((4,), ((1, -1),), Mask(), 0, 1)
        self.assertEqual(a, (2, Q(3, 2), (Q(-5, 2), 5)))
        c = merge(a, b)
        self.assertEqual(c, (4, Q(11, 8), (Q(3, 8), Q(1, 4))))
        self.assertEqual(merge(b, a), c)
        self.assertEqual(normalize(c), (Q(3, 11), Q(2, 11)))

    def test_identity_on_both_sides(self):
        e = identity(1)
        x = tile((2,), ((7,),), Mask(), 0, 1)
        self.assertEqual(tile((2,), ((7,),), Mask(), 0, 0), e)
        self.assertEqual(merge(e, e), e)
        self.assertEqual(merge(x, e), x)
        self.assertEqual(merge(e, x), x)
        self.assertEqual(x, State(2, 1, (7,)))

    def test_huge_common_offset(self):
        offset = Q(-(10**90 + 3), 2**60 + 7)
        scores = (offset, offset + 1, offset - 2)
        out = forward(scores, ((4,), (0,), (1,)), Mask(), (2, 5), "split", Q(3, 2))
        self.assertEqual(out.m, offset + 1)
        self.assertEqual(normalize(out), (Q(80, 53),))

    def test_window_and_blocks(self):
        mask = Mask(query=8, window=4, sinks=3, block_size=2, blocks=frozenset({0, 2, 3, 5}))
        keys = [j for j in range(12) if mask.allows(j)]
        self.assertEqual(keys, [0, 1, 5, 6, 7])
        scores = tuple(0 if j in keys else 500 for j in range(12))
        out = forward(scores, tuple((j,) for j in range(12)), mask, (1, 2), "linear")
        self.assertEqual(out, (0, 5, (19,)))

    def test_masked_derivatives(self):
        s, v, mask = (0, 1, 99), ((1,), (4,), (-100,)), Mask(1)
        state = forward(s, v, mask, (1,), "split")
        g = backward(s, v, mask, state, (2,))
        self.assertEqual(normalize(state), (3,))
        self.assertEqual(g.p, (Q(1, 3), Q(2, 3), 0))
        self.assertEqual(g.dp, (2, 8, -200))
        self.assertEqual(g.D, 6)
        self.assertEqual(g.ds, (Q(-4, 3), Q(4, 3), 0))

    def test_singleton_support(self):
        s, v, mask = (-10, 99), ((-7, 9), (8, 0)), Mask(0, 1, 8)
        state = forward(s, v, mask, (1,), "linear")
        self.assertEqual(normalize(state), v[0])
        self.assertEqual(backward(s, v, mask, state, (3, 4)).ds, (0, 0))

    def test_exact_tail(self):
        state = forward((0, -151), ((0,), (1,)), Mask(), (1,), "linear")
        self.assertEqual(normalize(state), (Q(1, 2**151 + 1),))


class Guards(unittest.TestCase):
    def test_empty_mask(self):
        s, v, mask = (0,), ((1,),), Mask(blocks=frozenset())
        state = forward(s, v, mask, (2,), "split")
        self.assertEqual(state, identity(1))
        with self.assertRaises(ValueError):
            normalize(state)
        with self.assertRaises(ValueError):
            backward(s, v, mask, state, (1,))

    def test_domains(self):
        for base in (1, -1, Q(1, 2), 2.0, True):
            with self.assertRaises(ValueError):
                forward((0,), ((1,),), Mask(), (1,), "split", base)
        for x in (Q(1, 2), 1.0, False):
            with self.assertRaises(ValueError):
                forward((0, x), ((1,), (1,)), Mask(0), (1,), "split")
        with self.assertRaises(ValueError):
            merge(State(Q(1, 2), Q(1), (Q(1),)), State(0, Q(1), (Q(1),)))

    def test_bad_shapes(self):
        for scores, values in (((), ()), ((0,), ((),)), ((0, 1), ((0,), (0, 1))),
                               ((1,), ((1.0,),)), ((1,), ((1,), (1,)))):
            with self.assertRaises(ValueError):
                forward(scores, values, Mask(), (1,), "linear")

    def test_bad_offsets(self):
        for lo, hi in ((-1, 0), (1, 0), (0, 2), (True, 1), (0, 1.0)):
            with self.assertRaises(ValueError):
                tile((0,), ((1,),), Mask(), lo, hi)

    def test_bad_schedules(self):
        for widths in ((), (-1,), (0,), (1, 0), (1.0,), (True,)):
            with self.assertRaises(ValueError):
                forward((0,), ((1,),), Mask(), widths, "linear")
        for tree in ("linear", "split", "other"):
            with self.assertRaises(ValueError):
                reduce_tiles([], tree)

    def test_manual_states(self):
        out = normalize(State(0, 3, (1,)))
        self.assertIsInstance(out[0], Q)
        self.assertEqual(out, (Q(1, 3),))
        for state in (State(None, 1, (0,)), State(None, 0, (1,)), State(0, -1, (0,)),
                      State(0.0, 1, (0,)), State(1, 1, (0.5,)), State(1, True, (0,))):
            for tree in ("linear", "split"):
                with self.assertRaises(ValueError):
                    reduce_tiles([state], tree)
            with self.assertRaises(ValueError):
                merge(identity(1), state)
            with self.assertRaises(ValueError):
                normalize(state)

    def test_bad_gradients(self):
        s, v, mask = (1,), ((2,),), Mask()
        state = tile(s, v, mask, 0, 1)
        for grad in ((1, 2), (True,), (1.0,), ()):
            with self.assertRaises(ValueError):
                backward(s, v, mask, state, grad)


if __name__ == "__main__":
    unittest.main()
