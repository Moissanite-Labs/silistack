"""Positive transformations, refusal cases and false generalizations."""

from fractions import Fraction as Q
import unittest

from moe_certs.cli import analyze, canonical, emit, report
from moe_certs.equilibrium import coordinate
from moe_certs.routing import solve, top_k, verify
from moe_certs.witness import accepts, generate, instance, unpack


class WitnessTests(unittest.TestCase):
    def test_report(self):
        obj = report()
        self.assertEqual((obj["fixed_flow"], obj["complete_flow"]), (8, 16))
        self.assertEqual(obj["entropy"]["deficit_ratio"], str(5**10))
        self.assertEqual(obj["aux_observed"], "159/200")
        self.assertEqual(obj["aux_softmax_strict_upper"], "709/920")
        self.assertEqual(obj["optimal_score"], "3488/25")
        self.assertEqual(obj["witness"]["coverage"], (8, 8) + (0,)*14)
        self.assertEqual(obj["witness"]["starved"], 14)
        self.assertEqual(obj["expert_choice_score"], "250")
        self.assertEqual(len(obj["grid"]), 16)
        for row in obj["grid"]:
            self.assertEqual(row["primal"], row["dual"])
            self.assertEqual(row["drops"], 0)
            if row["k"] > 1:
                self.assertEqual(row["uncovered"], 0)

    def test_strict_encoding(self):
        v = generate()
        b = emit(v)
        self.assertTrue(canonical(b))
        for bad in (b"", b" ", b"0\n", b"0"+b, b"+"+b, b"-"+b, b+b, b[:-1],
                    b"9"*2049, b.replace(b" ", b"  ", 1), b.replace(b" ", b"\t", 1),
                    b.replace(b"0", b"0.0", 1), b"\xff", b"\n"+b, b"1_0 "+b[2:]):
            self.assertFalse(canonical(bad))
        for x in (False, None, "0", Q(0), [], {}):
            self.assertFalse(accepts((x,) + v[1:]))
        for x in (None, set(v), iter(v), {}, True, []):
            self.assertFalse(accepts(x))

    def test_solve(self):
        raw = (b'{"scores":[["1/3",0],[2,1]],"k":1,"gamma":1,'
               b'"probabilities":[["1/2","1/2"],[1,0]]}')
        out = analyze(raw)
        self.assertEqual(out["auxiliary"], Q(3, 2))
        self.assertEqual(out["equilibrium"]["primal"], 2)
        self.assertEqual(out["hall"]["deficit"], 1)
        zero = analyze(raw.replace(b'"gamma":1', b'"gamma":0'))
        self.assertEqual(zero["complete_deficit"], 2)
        self.assertIsNone(zero["equilibrium"])
        for old, new in ((b'1/3', b'2/6'), (b'1/3', b'1/03'), (b'1/3', b'1'),
                         (b'1/3', b' 1/3'), (b'"k":1', b'"k":true'),
                         (b'1/2', b'1/3'), (b'"k":1', b'"k":1,"k":1'),
                         (b'"k":1', b'"k":1.0'), (b'"k":1', b'"k":NaN'),
                         (b'"k":1', b'"unknown":1'), (b'[2,1]', b'[]')):
            with self.assertRaises(ValueError):
                analyze(raw.replace(old, new))

    def test_cli_limits(self):
        raw = b'{"scores":[[0]],"k":1,"gamma":1}'
        for bad in (b"-0", b"true", b"1" + b"0"*620, b'"1/1"'):
            with self.assertRaises(ValueError):
                analyze(raw.replace(b"[0]", b"["+bad+b"]"))
        for bad in (b"[" + b"0,"*128 + b"0]", b"null", b"[[]]"):
            with self.assertRaises(ValueError):
                analyze(raw.replace(b"[0]", bad))
        with self.assertRaises(ValueError):
            analyze(raw.replace(b'"k":1', b'"k":9'))

    def test_coordinate(self):
        _, s = instance()
        b = coordinate(s, 1, 2, (0,)*8, 0)
        self.assertEqual(b[0], Q(-3, 200))
        self.assertEqual(verify(s, 1, 2, top_k(s, 1, b), b).primal, Q(3488, 25))
        self.assertLess(coordinate([[1, 0]], 1, 0, [0, 0], 0)[0], -1)
        self.assertEqual(coordinate([[1, 0]], 2, 1, [-1, 0], 0)[0], 0)
        for params in ((2, 0, [0, 0], 0), (1, 1, [0, 1], 0), (1, 1, [0, 0], 2)):
            with self.assertRaises(ValueError):
                coordinate([[1, 0]], *params)

    def test_coordinate_stall(self):
        s = ((1, 1, 0),)*3
        b = (0,)*3
        for e in range(3):
            self.assertEqual(coordinate(s, 1, 1, b, e), b)
        self.assertEqual(sum(max(row) for row in s), 3)
        self.assertEqual(solve(s, 1, 1).dual, 2)
        self.assertEqual(verify(s, 1, 1, ((0,), (1,), (2,)), (-1,-1,0)).primal, 2)

    def test_row_shifts(self):
        from moe_certs.routing import expert_choice
        p, scores = instance()
        self.assertEqual(top_k(p, 1), top_k(scores, 1))
        self.assertNotEqual(expert_choice(p, 2), expert_choice(scores, 2))
        self.assertEqual(unpack(generate())["assignment"],
                         tuple(row[0] for row in solve(p, 1, 2).assignment))
