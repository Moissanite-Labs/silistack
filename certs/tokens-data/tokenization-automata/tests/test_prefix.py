"""Independent length enumeration and adversarial byte codebook checks."""

import json
import sys
import unittest
from fractions import Fraction
from itertools import combinations_with_replacement, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prefix import certificate, corpora, kraft, obstructions, prefix_free, verify


class PrefixTests(unittest.TestCase):
    def test_corpus_payloads(self):
        expected = {
            "dyadic": (7168, [7, 4], 7168, 7168),
            "structured": (16000, [80, 21], 15647, 15648),
            "pseudorandom": (32692, [8173, 1024], 32579, 32580),
        }
        for name, data in corpora().items():
            cert = json.loads(json.dumps(certificate(data)))
            verify(data, cert)
            self.assertEqual((cert["bits"], cert["bits_per_byte"],
                              cert["entropy_floor_bits"], cert["entropy_ceil_bits"]),
                             expected[name])
            codes = {s: w for s, _, w in cert["codebook"]}
            payload = "".join(codes[s] for s in data)
            self.assertEqual(len(payload), cert["bits"])
            self.assertEqual(Fraction(*cert["compression_ratio"]),
                             Fraction(8 * len(data), len(payload)))
            symbols = {v: k for k, v in codes.items()}
            decoded = bytearray()
            prefix = ""
            for bit in payload:
                prefix += bit
                if prefix in symbols:
                    decoded.append(symbols[prefix])
                    prefix = ""
            self.assertEqual(prefix, "")
            self.assertEqual(decoded, data)

    def test_small_optima_by_length_enumeration(self):
        # A full tree with k leaves has depth at most k-1. Enumerate every
        # Kraft-feasible length vector within that bound, including ties.
        for k in range(2, 6):
            candidates = [
                lengths for lengths in product(range(1, k), repeat=k)
                if sum(1 << (k - 1 - length) for length in lengths) <= 1 << (k - 1)
            ]
            for counts in combinations_with_replacement(range(1, 5), k):
                best = min(sum(c * length for c, length in zip(counts, lengths))
                           for lengths in candidates)
                sample = b"".join(bytes([s]) * c for s, c in enumerate(counts))
                cert = certificate(sample)
                verify(sample, cert)
                self.assertEqual(cert["bits"], best)
                self.assertEqual(cert["kraft"], [1, 1])

    def test_singleton_and_empty_input(self):
        sample = b"\xff" * 11
        cert = certificate(sample)
        verify(sample, cert)
        self.assertEqual(cert["codebook"], [[255, 11, "0"]])
        self.assertEqual(cert["bits"], 11)
        self.assertEqual(cert["kraft"], [1, 2])
        self.assertEqual(cert["entropy_ceil_bits"], 0)
        for value in (b"", "text", None):
            self.assertRaises(ValueError, certificate, value)
            self.assertRaises(ValueError, verify, value, cert)

    def test_kraft_and_ambiguity(self):
        bad = obstructions()
        self.assertEqual(kraft(bad["overfull"]["words"]), Fraction(5, 4))
        witness = bad["ambiguous"]
        self.assertEqual(kraft(witness["words"]), Fraction(1))
        self.assertFalse(prefix_free(witness["words"]))
        self.assertEqual(witness["decodings"], [[0, 2], [1, 0]])
        self.assertFalse(prefix_free(["01", "01"]))
        self.assertTrue(prefix_free(["1", "00", "01"]))
        self.assertEqual(kraft(["0", "100"]), Fraction(5, 8))
        for malformed in (None, [], ["", "1"], ["02"], [0, 1], "01"):
            self.assertRaises(ValueError, kraft, malformed)
            self.assertRaises(ValueError, prefix_free, malformed)

    def test_valid_but_suboptimal_tree(self):
        sample = b"aaaabbcd"
        cert = certificate(sample)
        for row, word in zip(cert["codebook"], ("00", "01", "10", "11")):
            row[2] = word
        cert.update(bits=16, bits_per_byte=[2, 1], compression_ratio=[4, 1])
        self.assertRaises(ValueError, verify, sample, cert)

    def test_deterministic_ties(self):
        cert = certificate(b"ba")
        self.assertEqual(cert, certificate(b"ab"))
        self.assertEqual(cert["codebook"], [[97, 1, "0"], [98, 1, "1"]])
        cert["codebook"][0][2] = "1"
        cert["codebook"][1][2] = "0"
        self.assertRaises(ValueError, verify, b"ba", cert)

    def test_schema_and_entropy_forgeries(self):
        cert = certificate(b"abc")
        for field, wrong in (("extra", 0), ("bits", 5.0), ("entropy_floor_bits", 5),
                             ("entropy_ceil_bits", 4), ("compression_ratio", [48, 10]),
                             ("kraft", [True, 1]), ("bits_per_byte", "5/3"),
                             ("codebook", [[97, True, "10"], *cert["codebook"][1:]])):
            self.assertRaises(ValueError, verify, b"abc", {**cert, field: wrong})
        self.assertRaises(ValueError, verify, b"abd", cert)
        self.assertRaises(ValueError, verify, b"abc", None)


if __name__ == "__main__":
    unittest.main()
