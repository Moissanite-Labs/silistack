"""Check the schema, order, and boundaries of the frozen certificate stream."""

from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certs.stream import DATA, NATIVE, check_file, counts, encode, generate


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = generate()

    def test_coverage(self):
        self.assertEqual(counts(self.expected), {
            10: 20, 11: 14, 12: 14, 13: 108, 14: 2, 15: 4, 20: 32,
            21: 4, 30: 136, 31: 136, 32: 1, 33: 7, 40: 50,
        })
        widths = {10: 7, 11: 5, 12: 5, 13: 16, 14: 16, 15: 9, 20: 33,
                  21: 11, 30: 13, 31: 11, 32: 13, 33: 6, 40: 17}
        lines = self.expected.splitlines()
        self.assertEqual(len(set(lines)), len(lines))
        for line in lines:
            fields = [int(s) for s in line.split()]
            self.assertEqual(len(fields), widths[fields[0]])

    def test_exact_bytes(self):
        check_file(DATA, self.expected)
        self.assertEqual(subprocess.check_output([NATIVE, "--emit"]), self.expected)
        self.assertEqual(subprocess.check_output([NATIVE, DATA]), b"C11 verified 528 records\n")

    def test_encoding(self):
        self.assertEqual(encode([(1, 0, -4), (2, 3)]), b"1 0 -4\n2 3\n")
        with self.assertRaises(TypeError):
            encode([()])
        for field in (True, None, b"1", "1", 1.0):
            with self.assertRaises(TypeError):
                encode([(1, field)])

    def test_native_usage(self):
        for args in ([], ["--emit", "--emit"], [DATA.parent / "missing"]):
            result = subprocess.run([NATIVE, *args], capture_output=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
