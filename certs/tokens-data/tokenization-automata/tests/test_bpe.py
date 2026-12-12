"""Greedy order, byte preservation and examples where boundaries matter."""

from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bpe import BPE, example, obstructions, samples


class MergeTests(unittest.TestCase):
    def test_examples(self):
        model = example()
        for data in samples():
            with self.subTest(size=len(data)):
                ids = model.certificate(data)
                self.assertEqual(model.encode(model.decode(ids)), ids)
        self.assertEqual(model.encode(b"\0\xff\0"), [264])
        self.assertEqual(model.encode("🌍".encode()), [267])
        self.assertEqual(model.encode(b" the"), [271])

    def test_leftmost_and_stale_candidates(self):
        for size in range(64):
            self.assertEqual(BPE([(0, 0)]).encode(bytes(size)),
                             [256] * (size // 2) + [0] * (size % 2))
        model = BPE([(0, 1), (1, 0), (256, 256), (258, 258), (256, 0)])
        for n in range(10):
            for word in product(range(2), repeat=n):
                model.certificate(bytes(word))

    def test_random_topologies(self):
        rng = Random(114)
        for _ in range(50):
            pairs = []
            for i in range(20):
                pool = [0, 1, 2] + list(range(256, 256 + i))
                while True:
                    pair = (rng.choice(pool), rng.choice(pool))
                    if pair not in pairs:
                        pairs.append(pair)
                        break
            model = BPE(pairs)
            model.certificate(bytes(rng.choices(range(3), k=100)))

    def test_invalid_rules(self):
        for rules in ([(0, 0), (0, 0)], [(256, 0)], [(0, 257), (0, 256)],
                      [(0, -1)], [(True, 1)], [(1.0, 1)], [()], [None], [(1, 2, 3)]):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                BPE(rules)

    def test_invalid_ids_and_noncanonical_streams(self):
        model = example()
        for bad in ([-1], [True], [2.0], [375], [10**100]):
            with self.assertRaises(ValueError):
                model.decode(bad)
        for ids in ([97, 98, 99], [257, 99], [258], [97, 257]):
            with self.assertRaises(ValueError):
                model.verify(b"abc", ids)
        with self.assertRaises(ValueError):
            model.encode("abc")

    def test_large_graph_with_small_output_budget(self):
        chain = [(0, 0)] + [(i, i) for i in range(256, 2000)]
        model = BPE(chain)
        with self.assertRaises(ValueError):
            model.decode([2000], limit=64)
        self.assertEqual(model.decode([261], limit=64), bytes(64))
        self.assertEqual(model.decode([], limit=0), b"")

    def test_dead_token_and_nonassociativity(self):
        witness = obstructions()
        self.assertNotEqual(witness["left"], witness["right"])
        model = example()
        for size in range(8):
            for word in product(b"abc", repeat=size):
                self.assertNotIn(witness["dead"], model.encode(bytes(word)))

    def test_healing_can_require_more_than_one_token(self):
        # cd displaces bc, exposing ab, which in turn displaces xa.
        model = BPE([(99, 100), (98, 99), (97, 98), (120, 97)])
        self.assertEqual(model.encode(b"xabc"), [259, 257])
        self.assertEqual(model.encode(b"xabcd"), [120, 258, 256])
        self.assertEqual(model.healing(b"xabc", [b"d"])["blocked"], ["64"])
        with self.assertRaises(ValueError):
            model.healing(b"", [b"d"])


if __name__ == "__main__":
    unittest.main()
