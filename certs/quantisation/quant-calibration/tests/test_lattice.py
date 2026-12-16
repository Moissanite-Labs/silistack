import ctypes as ct
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import lattice
import native


def exhaustive(nums, den, k):
    # In a coset each coordinate can be rounded up or down. A larger move
    # by an even integer preserves parity and cannot improve the minimum.
    choices = []
    unit = den*k
    for shift in range(1 if len(nums) == 4 else 2):
        bases = [(2*a - shift*unit)//(2*unit) for a in nums]
        for v in product(*((b, b+1) for b in bases)):
            if sum(v) % 2 == 0:
                choices.append(sum((2*a - (2*b+shift)*unit)**2 for a, b in zip(nums, v)))
    return Q(min(choices), 4*den*den)


class LatticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = native.library()

    def test_root_completeness(self):
        for n, count in ((4, 24), (8, 240)):
            vectors = list(product((-2, 0, 2), repeat=n))
            if n == 8:
                vectors.extend(product((-1, 1), repeat=n))
            roots = {v for v in vectors if sum(v) % 4 == 0 and sum(a*a for a in v) == 8}
            self.assertEqual(len(roots), count)
            self.assertEqual(set(lattice.ROOTS[n]), roots)

    def test_exhaustive_distances(self):
        rng = Random(8051)
        for n in (4, 8):
            for _ in range(64):
                k, den = rng.randint(1, 7), rng.randint(1, 15)
                nums = [rng.randint(-99, 99) for _ in range(n)]
                x = [Q(a, den) for a in nums]
                row = lattice.certify(x, k)
                lattice.verify(row)
                native.check_point(self.lib, x, k, row["code2"])
                self.assertEqual(Q(row["distance2"]), exhaustive(nums, den, k))

    def test_half_coset_tie(self):
        row = lattice.certify([Q(1, 4)] * 8)
        self.assertEqual(row["ties"], 1)
        self.assertIsNone(row["shadow"])
        other = dict(row, code2=[1]*8, shell="2",
                     shadow={"factor2": "1/4", "point": ["1/4"]*8, "squares": ["1/16"]*8})
        lattice.verify(other)
        native.check_point(self.lib, [Q(1, 4)]*8, 1, other["code2"])

    def test_direction(self):
        for k in (1, 3, 10):
            row = lattice.certify([Q(79*k, 101), Q(119*k, 101), 0, 0], k)
            self.assertEqual(row["energy"], row["shell"])
            self.assertEqual(row["shadow"]["point"], [str(k), str(k), "0", "0"])
            row["shadow"]["point"][0] = str(-k)
            with self.assertRaisesRegex(ValueError, "direction"):
                lattice.verify(row)
        irrational = lattice.certify([1, 1, Q(1, 3), 0])
        self.assertIsNone(irrational["shadow"]["point"])
        self.assertEqual(irrational["shadow"]["factor2"], "19/18")
        lattice.verify(irrational)

    def test_nonoptimal(self):
        for n in (4, 8):
            origin = lattice.certify([0]*n)
            for r in lattice.ROOTS[n]:
                x = [Q(a, 2) for a in r]
                bad = dict(origin, x=list(map(str, x)))
                with self.assertRaisesRegex(ValueError, "closer"):
                    lattice.verify(bad)
                with self.assertRaisesRegex(ValueError, "status 2"):
                    native.check_point(self.lib, x, 1, [0]*n)

    def test_membership(self):
        for code in ([1]*4, [2, 0, 0, 0], [False]*4, [1]*7+[0], [1]*7+[-1]):
            rec = lattice.certify([0]*len(code))
            with self.assertRaises(ValueError):
                lattice.verify(dict(rec, code2=code))
            with self.assertRaises(ValueError):
                native.check_point(self.lib, [0]*len(code), 1, code)

    def test_native_domain(self):
        vec = ct.c_int32 * 4
        call = self.lib.lattice_check
        for n, nums, den, scale, z in (
            (3, vec(), 1, 1, vec()), (4, None, 1, 1, vec()), (4, vec(), 1, 1, None),
            (4, vec(), 0, 1, vec()), (4, vec(), 1, 0, vec()), (4, vec(), 10001, 1, vec()),
            (4, vec(), 1, 10001, vec()), (4, vec(-10001), 1, 1, vec()),
            (4, vec(), 1, 1, vec(2**31-1)),
        ):
            self.assertEqual(call(n, nums, den, scale, z), 1)
        self.assertEqual(call(4, vec(-10000), 10000, 10000, vec()), 0)

    def test_bad_arguments(self):
        for x, k in (([0]*4, True), ([0]*4, -1), ([0]*4, 0), ([0]*3, 1), ([0.0]*8, 1)):
            with self.assertRaises(ValueError):
                lattice.certify(x, k)


if __name__ == "__main__":
    unittest.main()
