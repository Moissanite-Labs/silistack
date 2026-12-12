"""Independent small examples and adversarial checks for the exact oracle."""

from copy import deepcopy
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attention import BLOCK_SIZES, certify, fragmentation, make_batch


def tiny():
    """Two heads, two live tokens on the second page, and nonzero padding."""
    q = [2, -1, 0, 1, 3, 1, 0, -2]
    k = [1, 2, 0, 1, 0, 1, 1, 1, -1, 1, 0, 0, 1, 1, 0, 1]
    v = [1, 2, 3, 4, 5, 6, 7, 8, 1, 0, -2, 1, -3, 1, 2, -1]
    request = {"L": 2, "table": [1], "q": q, "k": k, "v": v}
    return {"B": 4, "bits": 8, "M": 2, "H": 2, "D": 4,
            "k": [127] * 32 + k + [-128] * 16,
            "v": [-128] * 32 + v + [127] * 16, "requests": [request]}


class AttentionTests(unittest.TestCase):
    def test_hand_computed_attention(self):
        result = certify(tiny())
        self.assertEqual(result["requests"], [{
            "scores": [1, -1, -3, 2],
            "out": [-2, 2, 9, 1, -11, -4, -3, -10],
            "scaled": [[-1, 1], [1, 1], [9, 2], [1, 2],
                       [-11, 2], [-2, 1], [-3, 2], [-5, 1]],
            "waste": 2, "residual": [0, 1], "slots": [4, 5],
        }])

    def test_page_permutations(self):
        for table in permutations(range(3)):
            with self.subTest(table=table):
                k, v = [0] * 12, [0] * 12
                slots = [4 * page + o for page in table for o in range(4)][:9]
                for t, slot in enumerate(slots):
                    k[slot] = t
                    v[slot] = 8 - t
                req = {"L": 9, "table": list(table), "q": [-1],
                       "k": list(range(9)), "v": list(reversed(range(9)))}
                batch = {"B": 4, "bits": 8, "M": 3, "H": 1, "D": 1,
                         "k": k, "v": v, "requests": [req]}
                result = certify(batch)["requests"][0]
                self.assertEqual(result["slots"], slots)
                self.assertEqual(result["scores"], [-i for i in range(9)])
                self.assertEqual(result["out"], [-84])

    def test_shared_prefix_and_signed_extremes(self):
        for B in BLOCK_SIZES:
            for bits in (8, 16):
                with self.subTest(B=B, bits=bits):
                    batch = make_batch(2, B, bits)
                    result = certify(batch)
                    first, _, _, last = result["requests"]
                    self.assertEqual(first["slots"][:B], last["slots"][:B])
                    self.assertTrue(set(first["slots"][B:]).isdisjoint(last["slots"][B:]))
                    limit = 1 << (bits - 1)
                    self.assertEqual(first["scores"][0], 25 * limit ** 2)
                    self.assertEqual(first["scores"][1], 25 * (limit - 1) ** 2)
                    self.assertEqual(result["reservation"], 3 * B)
                    self.assertEqual(result["waste"], B + 2)
                    self.assertEqual(result["reserved_waste"], 5 * B + 2)

    def test_empty_sequence(self):
        batch = tiny()
        batch["requests"][0].update(L=0, table=[], k=[], v=[])
        result = certify(batch)["requests"][0]
        self.assertEqual((result["scores"], result["out"]), ([], [0] * 8))
        self.assertEqual(result["slots"], [])
        self.assertEqual(result["waste"], 0)

    def test_non_square_dimension_rejected_even_if_well_shaped(self):
        request = {"L": 1, "table": [0], "q": [1, 1], "k": [1, 1], "v": [1, 1]}
        with self.assertRaisesRegex(ValueError, "square"):
            certify({"B": 4, "bits": 8, "M": 1, "H": 1, "D": 2,
                     "k": [1] * 8, "v": [1] * 8, "requests": [request]})

    def test_shape_and_type_rejections(self):
        for bad in ({"B": 4.0}, {"B": 3}, {"bits": 32}, {"bits": 8.0},
                    {"H": 0}, {"D": 3}, {"D": True}, {"M": 0}, {"extra": 1},
                    {"requests": []}, {"requests": [None]}, {"v": [0]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                certify({**tiny(), **bad})
        for bad in ({"L": -1}, {"L": True}, {"table": [True]}, {"table": [1.0]},
                    {"table": [0, 1]}, {"table": []}, {"table": [-1]},
                    {"table": [2]}, {"table": [0]}, {"q": []}, {"k": [1]}):
            batch = tiny()
            batch["requests"][0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                certify(batch)

    def test_signed_range_and_exact_domain(self):
        for key in ("q", "k", "v"):
            for invalid in (-129, 128, False, 1.0, "0"):
                batch = tiny()
                batch["requests"][0][key][0] = invalid
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    certify(batch)

    def test_reject_repeated_page_even_when_contents_match(self):
        request = {"L": 8, "table": [0, 0], "q": [0], "k": [0] * 8, "v": [0] * 8}
        batch = {"B": 4, "bits": 8, "M": 2, "H": 1, "D": 1,
                 "k": [0] * 8, "v": [0] * 8, "requests": [request]}
        with self.assertRaisesRegex(ValueError, "alias"):
            certify(batch)

    def test_null_query_cannot_hide_row_corruption(self):
        for field in ("k", "v"):
            batch = tiny()
            batch["requests"][0]["q"] = [0] * 8
            batch[field][32] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "KV row"):
                certify(batch)

    def test_padding_is_unobservable(self):
        batch = tiny()
        before = deepcopy(batch)
        reference = certify(batch)
        self.assertEqual(batch, before)
        for field in ("k", "v"):
            batch[field][:32] = [0] * 32
            batch[field][-16:] = [0] * 16
        self.assertEqual(certify(batch), reference)


class FragmentationTests(unittest.TestCase):
    def test_all_short_tight_bound(self):
        for B in BLOCK_SIZES:
            count, capacity = 7, 128 * B
            result = fragmentation([1] * count, B, capacity)
            self.assertEqual(result["waste"], count * (B - 1))
            self.assertEqual(result["bound"], result["waste"])
            self.assertLess(result["waste"], count * B)
            self.assertEqual(result["reserved_waste"], count * (capacity - 1))

    def test_every_tail_offset(self):
        for B in BLOCK_SIZES:
            for length in range(3 * B + 1):
                result = fragmentation([length], B)
                blocks, remainder = divmod(length, B)
                expected = (blocks + int(remainder != 0)) * B
                self.assertEqual(result["waste"], expected - length)
                self.assertEqual(result["reservation"], expected)

    def test_invalid_capacity_and_lengths(self):
        for lengths, B, capacity in (([], 4, 8), ([1, -1], 4, 8), ([0], 3, 8),
                                     ([5], 4, 4), ([True], 4, 4), ([0], 4, False)):
            with self.assertRaises(ValueError):
                fragmentation(lengths, B, capacity)


if __name__ == "__main__":
    unittest.main()
