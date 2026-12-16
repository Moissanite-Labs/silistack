import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import native
import ternary


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = native.library()
        cls.paths = [k for k in native.PATHS if cls.lib.ternary_paths() & k]
        cls.fallback = native.library("scalar.so")

    def compare(self, matrix, scales, x):
        expected = ternary.oracle(matrix, scales, x)
        image = ternary.pack(matrix)
        product = native.Product(self.lib, image, scales, x)
        for path in self.paths + [0]:
            self.assertEqual(list(product.run(path)), expected, (image.cols, path))
        portable = native.Product(self.fallback, image, scales, x)
        self.assertEqual(list(portable.run()), expected)

    def test_shapes(self):
        widths = (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 66, 95, 127, 128,
                  129, 191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1025, 2051)
        trials = itertools.product((1, 3, 8), widths, (0, 1, 10, 50, 58, 99, 100))
        for seed, shape in enumerate(trials):
            self.compare(*ternary.example(*shape, seed=seed))

    def test_exact_158(self):
        # 1,600 weights, 528 signs, 25 int16 scales. Exactly 316 bytes.
        matrix = [[(-1)**j if (i*64+j)*7 % 1600 < 528 else 0 for j in range(64)]
                  for i in range(25)]
        p = ternary.pack(matrix)
        scales = list(range(-12, 13))
        self.assertEqual((len(p.masks), len(p.signs)), (200, 66))
        self.assertEqual(100*8*(len(p.masks) + len(p.signs) + 2*len(scales)), 158*1600)
        self.compare(matrix, scales, list(range(-32, 32)))

    def test_sign_stream(self):
        for shift in range(8):
            prefix = [1] * shift + [0] * (64 - shift)
            row = prefix + [-1] * 64 + [0] * 64 + [1] * 65
            self.compare([row, row], [-32768] * 10, [-32768] * len(row))
        self.compare([[sign] * 4097 for sign in (-1, 0, 1)],
                     [-32768] * 195, [-32768] * 4097)

    def test_all_short_vectors(self):
        # The sign cursor traverses every possible sequence of length up to seven.
        matrix = list(itertools.product((-1, 0, 1), repeat=7))
        self.compare(matrix, [32767] * len(matrix), [3**i for i in range(7)])

    def test_known_bytes(self):
        p = ternary.pack([[-1, 0, 1], [1, -1, -1]])
        self.assertEqual(p.masks, b"\x05" + bytes(7) + b"\x07" + bytes(7))
        self.assertEqual(p.signs, b"\x19")
        self.compare([[-1, 0, 1], [1, -1, -1]], [2, -3], [11, -3, 5])

    def test_contract(self):
        self.assertEqual(self.fallback.ternary_paths(), 1)
        self.assertIn(1, self.paths)
        for lib in self.lib, self.fallback:
            p = native.Product(lib, ternary.pack([[-1], [1]]), [1, 2], [5])
            for path in (0, 1, 2, 4, 3, 8):
                if path and (path not in native.PATHS or not path & lib.ternary_paths()):
                    self.assertEqual(p.call(path, *p.args), 3)
                    continue
                for i, value, status in (
                    (0, 0, 1), (1, 0, 1), (0, 2**31, 1), (1, 2**31, 1),
                    (2, None, 1), (4, None, 1), (6, None, 1), (8, None, 1), (10, None, 1),
                    (3, 15, 2), (5, 0, 2), (5, 2, 2), (7, 1, 2), (9, 2, 2), (11, 3, 2),
                    (2, bytes(15) + b"\x80", 2), (4, b"\x81", 2),
                ):
                    args = list(p.args)
                    args[i] = value
                    p.y[:] = [-234, 33]
                    self.assertEqual(p.call(path, *args), status, (i, value))
                    self.assertEqual(list(p.y), [-234, 33])

    def test_bad_input(self):
        for invalid in ([], [[]], [[0], []], [[2]], [[True]], [[-1.0]]):
            with self.assertRaises(ValueError):
                ternary.pack(invalid)
        for scales, x in (([32768], [0]), ([0], [-32769]), ([False], [0]), ([], [0])):
            with self.assertRaises(ValueError):
                native.Product(self.lib, ternary.pack([[1]]), scales, x)
            with self.assertRaises(ValueError):
                ternary.oracle([[1]], scales, x)


if __name__ == "__main__":
    unittest.main()
