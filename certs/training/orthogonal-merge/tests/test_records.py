"""Check record boundaries and exercise the C proof checker directly."""

import io
import json
import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import exact as ex
from src.replay import Ratio, Replay, pack, ratio
from src.verify import MAX_BYTES, rational, verify, verify_stream

DATA = (ROOT / "data" / "certificates.jsonl").read_bytes()


def encoded(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":")).encode()


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(map(json.loads, DATA.splitlines()))

    def test_corpus(self):
        expected = dict(group=12, pair=12, optimum=6, indefinite=4, asymmetric=2,
                        singular=1, half_turn=1, reflection=1, blocks=10, drift=3)
        self.assertEqual(verify_stream(io.BytesIO(DATA)), expected)
        self.assertEqual(verify_stream(io.BytesIO(DATA), Replay()), expected)

    def test_rational_encoding(self):
        for v in ("1.0", "01", "+2", "-0", "-02/3", "3/6", "0/2", "1/0", "1/1",
                  0, 1.5, True, [], None, "2/-5", "1e3", " 3", "1" * 41):
            self.assertRaises(ValueError, rational, v)
        self.assertEqual(rational("-10/11"), F(-10, 11))

    def test_invalid_frames(self):
        first = DATA.splitlines(keepends=True)[0]
        for wire in (b"", first[:-1], first * 2, first + b"\n", b" " + first,
                     first.replace(b"\n", b"\r\n"), b'{"a":NaN}\n', b"\xff\n",
                     b"[" * 2000 + b"]" * 2000 + b"\n", b"x" * (MAX_BYTES + 1) + b"\n"):
            self.assertRaises(ValueError, verify_stream, io.BytesIO(wire))

    def test_malformed_shapes_and_types(self):
        for row in self.rows:
            for key in row:
                if type(row[key]) is list:
                    for bad in (False, {}, [[]], [], [[1]], None):
                        self.assertRaises(ValueError, verify, encoded({**row, key: bad}))
            self.assertRaises(ValueError, verify, encoded({**row, "kind": []}))
        row = next(r for r in self.rows if r["kind"] == "pair")
        self.assertRaises(ValueError, verify, encoded({**row, "combined": [["0"], ["0"]]}))
        row = next(r for r in self.rows if r["kind"] == "blocks")
        self.assertRaises(ValueError, verify, encoded({**row, "vector": [True, 0]}))
        self.assertRaises(ValueError, verify, encoded({**row, "vector": [1 << 31, 0]}))

    def test_forged_proofs(self):
        row = next(r for r in self.rows if r["kind"] == "indefinite")
        # A feasible matrix with its true objective still has to improve the score.
        tie = {**row, "better": row["u"], "improved": row["score"]}
        self.assertRaises(ValueError, verify, encoded(tie))
        fake = {**row, "kind": "optimum", "lower": [["1", "0"], ["0", "1"]], "d": ["3", "-2"]}
        for key in ("better", "improved", "direction"):
            del fake[key]
        self.assertRaises(ValueError, verify, encoded(fake))
        pair = next(r for r in self.rows if r["kind"] == "pair" and r["defect2"] != "0")
        self.assertRaises(ValueError, verify, encoded({**pair, "defect2": "0"}))

    def test_drift_contrasts(self):
        rows = [r for r in self.rows if r["kind"] == "drift"]
        self.assertEqual([r["steps"] for r in rows], [200, 300, 500])
        for row in rows:
            self.assertNotEqual(row["q30_residual"], 0)
            self.assertNotEqual(float.fromhex(row["det_error"]), 0)
            self.assertNotEqual(float.fromhex(row["norm2_error"]), 0)
            self.assertGreater(float.fromhex(row["gram_error2"]), 0)
            self.assertRaises(ValueError, verify, encoded({**row, "steps": 10**9}))
            self.assertRaises(ValueError, verify, encoded({**row, "steps": row["steps"] - 1}))


class NativeProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = Replay()

    def test_group_claims(self):
        a = ex.plane(2, 0, 1, F(1, 2))
        q = ex.cayley(a)
        x, w = ex.matrix([[2], [1]]), ex.matrix([[1, 2, 0], [3, 4, 0]])
        args = [a, q, x, w, ex.mul(q, w), ex.gram(w), F(5)]
        self.assertTrue(self.replay.group(*args))
        for i, value in enumerate(args):
            bad = args.copy()
            bad[i] = ex.scale(value, -1) if i < 6 else F(6)
            if i == 2:
                bad[i] = ex.scale(x, 2)
            self.assertFalse(self.replay.group(*bad), i)

    def test_pair_claims(self):
        a, b = ex.plane(3, 0, 1, 1), ex.plane(3, 1, 2, 1)
        avg = ex.cayley(ex.scale(ex.add(a, b), F(1, 2)))
        args = [a, b, ex.cayley(a), ex.cayley(b), avg, *ex.holonomy(a, b)]
        self.assertTrue(self.replay.pair(*args))
        for i, value in enumerate(args):
            bad = args.copy()
            bad[i] = ex.scale(value, -1) if i < 6 else F(0)
            self.assertFalse(self.replay.pair(*bad), i)

    def test_principal_minors(self):
        u = ex.eye(3)
        for a, b, c, d, e, f in product((-1, 0, 1), repeat=6):
            s = ex.matrix([[a, b, c], [b, d, e], [c, e, f]])
            try:
                ex.ldl(s)
            except ValueError:
                self.assertFalse(self.replay.polar(s, u, s))
                self.assertTrue(self.replay.polar(s, u, s, ex.improve(s, u)))
            else:
                self.assertTrue(self.replay.polar(s, u, s))

    def test_polar_claims(self):
        u, s = ex.eye(2), ex.matrix([[2, 1], [0, 3]])
        self.assertFalse(self.replay.polar(s, u, s))
        self.assertFalse(self.replay.polar(s, u, s, u))
        self.assertFalse(self.replay.polar(s, u, s, ex.scale(u, 2)))
        self.assertTrue(self.replay.polar(s, u, s, ex.improve(s, u)))
        self.assertFalse(self.replay.polar(u, ex.scale(u, 2), ex.scale(u, 2)))
        self.assertFalse(self.replay.polar(u, u, s))

    def test_native_limits(self):
        self.assertRaises(ValueError, ratio, F(1 << 63))
        self.assertRaises(ValueError, ratio, F(1, 1 << 63))
        self.assertRaises(ValueError, pack, [[1]], 2, 2)
        self.assertRaises(ValueError, pack, ex.eye(7), 7, 7)
        lib = self.replay.lib
        for n in (0, 1, 7):
            self.assertEqual(lib.om_polar(n, None, None, None, None), 0)
            self.assertEqual(lib.om_pair(n, *([None] * 6), Ratio(0, 1)), 0)
            self.assertEqual(lib.om_group(n, n, *([None] * 6), Ratio(0, 1)), 0)
        unit = pack([[1]], 1, 1)
        for bad in (Ratio(0, 0), Ratio(1, -2), Ratio(-(1 << 63), 1)):
            self.assertEqual(lib.om_polar(1, bad, unit, bad, None), 0)

    def test_unrepresentable_intermediates(self):
        # Valid proofs outside the bounded verifier must fail closed.
        h = (1 << 63) - 1
        for s in ([[h, 0], [0, 2]], [[F(1, h), 0], [0, F(1, h - 1)]]):
            ex.polar(s, ex.eye(2))
            self.assertFalse(self.replay.polar(s, ex.eye(2), s))
        u = ex.scale(ex.eye(1), -1)
        self.assertFalse(self.replay.polar([[h]], u, [[-h]], ex.eye(1)))
        self.assertTrue(self.replay.polar([[h]], ex.eye(1), [[h]]))


if __name__ == "__main__":
    unittest.main()
