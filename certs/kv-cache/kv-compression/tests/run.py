"""Regression tests for proofs, packed execution and strict corpus handling."""

import io
import random
import struct
import sys
import unittest
from copy import deepcopy
from fractions import Fraction as F
from math import isqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certify import CORPUS, FAMILIES, Native, check_file, decode, encode
from src import drift, mla, oracle, quant, spectrum
from src.native import ISAS, Rat

SHAPES = ((128, 1), (128, 15), (128, 16), (129, 17), (256, 31), (511, 32),
          (512, 33), (1024, 63), (2048, 64), (4096, 65), (4097, 127), (8192, 128),
          (16384, 128), (16384, 129), (16384, 257))


class Certificates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Native()
        with CORPUS.open("rb") as stream:
            cls.rows = {r["name"]: r for r in check_file(stream, cls.native)}

    def reject_both(self, row):
        with self.assertRaises(ValueError):
            FAMILIES[row["kind"]].verify(row)
        with self.assertRaises(ValueError):
            self.native.verify(row)

    def test_compression(self):
        self.assertEqual(self.rows["rank-one"]["claims"]["content_fraction"], "1/32")
        self.assertEqual(self.rows["diagonal-obstruction"]["claims"]["total_fraction"], "2/5")
        self.assertEqual(self.rows["four-head"]["claims"]["output"],
                         ["862/5", "-287/3", "1367/15"])

    def test_rotation_boundary(self):
        y = self.rows["diagonal-obstruction"]["claims"]
        self.assertEqual([y[key][0][0] for key in ("coupled", "naive", "gaps", "decoupled")],
                         ["-8/5", "-4/5", "-4/5", "1"])
        self.assertEqual(y["gaps"][0][1], "0")
        bad = deepcopy(self.rows["diagonal-obstruction"])
        bad["inputs"]["position"]["query_rotation"] = [1, 1]
        self.reject_both(bad)

    def test_commuting_control(self):
        row = deepcopy(self.rows["diagonal-obstruction"])
        for head in row["inputs"]["heads"]:
            head["uk"] = [[1, 0], [0, 1]]
        row["claims"] = mla.certify(row["inputs"])
        self.assertEqual(row["claims"]["coupled"], row["claims"]["naive"])
        self.reject_both(row)  # A valid equality is a false obstruction witness.

    def test_decoupled_rectangular(self):
        x = deepcopy(self.rows["rectangular"]["inputs"])
        x["position"] = self.rows["relative-positions"]["inputs"]["position"]
        y = mla.certify(x)
        self.assertIn("decoupled", y)
        self.assertNotIn("gaps", y)

    def test_bad_weights(self):
        for weights in (["-1", "2"], ["1/2", "1/3"]):
            bad = deepcopy(self.rows["diagonal-obstruction"])
            bad["inputs"]["heads"][0]["alpha"] = weights
            self.reject_both(bad)

    def test_spectrum(self):
        for row in self.rows.values():
            if row["kind"] != "spectrum":
                continue
            y = row["claims"]
            roots = []
            for value in map(F, y["gram_spectrum"]):
                root = F(isqrt(value.numerator), isqrt(value.denominator))
                self.assertEqual(root*root, value)
                roots.append(root)
            self.assertEqual(roots[:len(row["inputs"]["sigma"])], list(map(F, row["inputs"]["sigma"])))
            if y["tail_energy"] != "0":
                self.assertGreater(F(y["logit_squared"][0][0]), 0)
                self.assertEqual(y["slack"][0][0], "0")
                self.assertGreater(F(y["slack"][1][0]), 0)
        self.assertEqual(self.rows["tall"]["claims"]["capture"], "5/7")
        self.assertEqual(self.rows["full-rank"]["claims"]["capture"], "1")
        self.assertEqual(self.rows["rank-zero"]["claims"]["capture"], "0")

    def test_nonorthogonal_fake_preserving_product(self):
        bad = deepcopy(self.rows["tall"])
        for key, factor in (("U", 2), ("V", F(1, 2))):
            for row in bad["inputs"][key]:
                row[0] = str(F(row[0])*factor)
        self.reject_both(bad)

    def test_unsorted_spectrum_preserving_product(self):
        bad = deepcopy(self.rows["tall"])
        x = bad["inputs"]
        for row in [x["sigma"], *x["U"], *x["V"]]:
            row[0], row[1] = row[1], row[0]
        self.reject_both(bad)

    def test_false_sharpness(self):
        bad = deepcopy(self.rows["wide"])
        y = bad["claims"]
        y["logit_squared"][1][0] = y["bound_squared"][1][0]
        y["slack"][1][0] = "0"
        self.reject_both(bad)

    def test_degenerate_factorization(self):
        for rank in (0, 1, True, -1):
            x = {"K": [["0"]], "U": [["1"]], "V": [["1"]], "queries": [["3"]],
                 "sigma": ["0"], "rank": rank}
            with self.assertRaises(ValueError):
                spectrum.certify(x)

    def test_centering(self):
        y = self.rows["offset"]["claims"]["groups"][0]["K"]
        self.assertEqual(y["mse_gain"], "4096")
        self.assertEqual(y["codes"], y["raw_codes"])
        self.assertEqual(y["sse"]["raw"], "8194")
        self.assertEqual(y["sse"]["centered"], "2")
        self.assertEqual(self.rows["ties"]["claims"]["groups"][0]["K"]["mse_gain"], "-1/2")
        for row in self.rows.values():
            if row["kind"] == "quant":
                for group in row["claims"]["groups"]:
                    for channel in group.values():
                        difference = F(channel["sse"]["raw"]) - F(channel["sse"]["centered"])
                        self.assertEqual(difference, sum(F(channel[k]) for k in
                                         ("offset_energy", "cross", "code_change")))

    def test_bad_affine(self):
        for key, value in [("rotation", [[1, 0], [0, 2]]), ("step", [0, 1]), ("zero", [1, 8])]:
            bad = deepcopy(self.rows["rotated"])
            bad["inputs"]["groups"][0][key] = value
            self.reject_both(bad)

    def test_groups(self):
        row = self.rows["rotated"]
        self.assertEqual([h["group"] for h in row["inputs"]["heads"]], [0, 0, 1, 1])
        self.assertEqual(row["claims"]["groups"][0]["K"]["cross"], "84/5")
        bad = deepcopy(row)
        bad["inputs"]["heads"][0]["group"] = 1
        self.reject_both(bad)

    def test_zero_logit(self):
        for key in ("raw", "calibrated", "bf16", "centered", "centered_bf16"):
            bad = deepcopy(self.rows["rotated"])
            head = bad["claims"]["heads"][3]
            self.assertEqual(head["exact"][1], "0")
            self.assertEqual(head["relative"][key][1], "undefined")
            head["relative"][key][1] = "0"
            self.reject_both(bad)

    def test_uncentered_collapse(self):
        y = self.rows["outlier"]["claims"]["heads"][0]
        self.assertEqual(y["exact"][0], "1/1024")
        self.assertEqual([y["relative"][k][0] for k in
                          ("raw", "calibrated", "bf16", "centered", "centered_bf16")],
                         ["2048", "2048", "522240", "0", "0"])

    def test_finite_rank_loss(self):
        for name, det in (("bf16", "1024"), ("binary32", "67108864")):
            y = self.rows[name]["claims"]
            self.assertEqual(y["determinants"], [det, det, "0"])
            self.assertEqual(y["max_gap"], "2")

    def test_rounding(self):
        for p in (8, 24):
            self.assertEqual(drift.rounded((1 << p)+1, p), 1 << p)
            self.assertEqual(drift.rounded(-(1 << p)-3, p), -(1 << p)-4)
            unit = F(2)**(-125-p)
            self.assertEqual(drift.rounded(unit/2, p), 0)
            self.assertEqual(drift.rounded(3*unit/2, p), 2*unit)
            with self.assertRaises(ValueError):
                drift.rounded(1 << 128, p)

    def test_native_bf16(self):
        for x in [65791, 65793, *range(-4100, 4101, 3)]:
            bits = struct.unpack("<I", struct.pack("<f", x))[0]
            rounded = self.native.lib.bf16_bits(bits)
            value = struct.unpack("<f", struct.pack("<I", rounded))[0]
            self.assertEqual(F(value), drift.rounded(x, 8))

    def test_noncanonical_inputs(self):
        for name, field in (("tall", "U"), ("rank-one", "cache"), ("outlier", "K")):
            for value in ("2/4", "0/0", "1e999999999", True, " +1"):
                bad = deepcopy(self.rows[name])
                target = bad["inputs"]
                if name == "outlier":
                    target = target["groups"][0]
                target[field][0][0] = value
                with self.assertRaises(ValueError):
                    FAMILIES[bad["kind"]].verify(bad)

    def test_native_rat_boundary(self):
        # A 1 x 1 spectrum with eigenvalue one and zero residual.
        values = (Rat*13)(*[Rat(n, 1) for n in (1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0)])
        fn = self.native.lib.check_spectrum
        self.assertEqual(fn(1, 1, 1, 1, 1, values, 13), 1)
        self.assertEqual(fn(1, 1, 1, 1, 1, values, 12), 0)
        self.assertEqual(fn(1, 1, 1, 1, 1, None, 13), 0)
        for n, d in ((2, 2), (1, 0), (1, -1), (-(1 << 63), 1), ((1 << 63)-1, 1)):
            values[1] = Rat(n, d)
            self.assertEqual(fn(1, 1, 1, 1, 1, values, 13), 0)

    def test_order_and_completeness(self):
        lines = CORPUS.read_bytes().splitlines(keepends=True)
        for edited in (lines[:-1], lines + lines[:1], lines[::-1], [lines[1], *lines[1:]]):
            with self.assertRaises(ValueError):
                check_file(io.BytesIO(b"".join(edited)), self.native)
        for data in (b"["*3000, b" "*65537, encode(None)):
            with self.assertRaises(ValueError):
                decode(data)

    def test_packing_examples(self):
        self.assertEqual(oracle.pack(2, [0, 1, -2, -1]), b"\xe4")
        self.assertEqual(oracle.pack(4, [-8, 7, -1]), b"\x78\x0f")
        self.assertEqual(oracle.pack(8, [-128, 127]), b"\x80\x7f")
        for args in ((2, [128], b"\x00", [1]), (4, [1], b"\x10", [1]),
                     (2, [0], b"\x00", [1 << 31]), (4, [1], b"", [])):
            with self.assertRaises(ValueError):
                oracle.scores(*args)

    def test_highest_magnitude(self):
        args = (8, [-128]*65536, b"\x80"*65536, [-(1 << 31)]*1024)
        self.assertEqual(oracle.scores(*args), [-(1 << 61)])
        self.native.check_scores(args, [-(1 << 61)])

    def test_end_to_end_absorption(self):
        # Use both shared latent heads as native queries. Compare scores to
        # explicitly expanded keys, including non-unit rational block scales.
        rng = random.Random(8843)
        for bits in (2, 4, 8):
            for rank in (17, 64, 129):
                blocks = (rank + 63)//64
                rows = [[rng.randrange(-(1 << (bits-1)), 1 << (bits-1))
                         for _ in range(rank)] for _ in range(7)]
                cache = b"".join(oracle.pack(bits, row) for row in rows)
                scales = [rng.randint(-7, 7) for _ in range(7*blocks)]
                x = {"hidden": [2, -1], "heads": [], "cache": [
                    [str(F(k*scales[t*blocks+j//64], 11)) for j, k in enumerate(row)]
                    for t, row in enumerate(rows)]}
                for _ in range(2):
                    x["heads"].append({"wq": [[1, 0], [-1, 2]],
                                      "uk": [[rng.randint(-3, 3), 1] for _ in range(rank)],
                                      "uv": [[2, -1] for _ in range(rank)],
                                      "wo": [[1], [3]], "alpha": ["1/7"]*7})
                y = mla.certify(x)
                for head, exact in zip(x["heads"], y["logits"]):
                    q = [3*a-2*b for a, b in head["uk"]]
                    args = bits, q, cache, scales
                    scores = oracle.scores(*args)
                    self.assertEqual([str(F(s, 11)) for s in scores], exact)
                    self.native.check_scores(args, scores)

    def test_score_grid(self):
        for bits in (2, 4, 8):
            for length, rank in SHAPES:
                with self.subTest(bits=bits, length=length, rank=rank):
                    args = oracle.sample(bits, length, rank)
                    self.native.check_scores(args, oracle.scores(*args))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Certificates)
    result = unittest.TestResult()
    suite.run(result)
    for test, details in result.errors + result.failures:
        print(test, details, file=sys.stderr)
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        sys.exit(1)
    rows = 3 * sum(n for n, _ in SHAPES)
    print(f"tests={result.testsRun} batches={3*len(SHAPES)} grid_tokens={rows}",
          "paths=" + ",".join(ISAS[i] for i in Certificates.native.paths), "bit_differences=0")
