"""Check reproducible serialization, framing and binding to the input suite."""

from io import BytesIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from records import DATA, cases, validate


class RecordTests(unittest.TestCase):
    def test_regeneration(self):
        expected = b"".join(case.produce() for case in cases())
        self.assertEqual(DATA.read_bytes(), expected)
        self.assertEqual(validate(BytesIO(expected)),
                         {"rules": 1, "bpe": 388, "dfa": 3, "prefix": 3, "obstruction": 3})

    def test_framing(self):
        data = DATA.read_bytes()
        first, second, third, rest = data.split(b"\n", 3)
        for invalid in (b"", data[:-1], data + b"\n", data + data,
                        b"\n".join([first, third, second, rest]),
                        b"\n".join([first, second, second, rest])):
            with self.assertRaises(ValueError):
                validate(BytesIO(invalid))

    def test_proof_bound_to_input(self):
        suite = list(cases())
        bpe, dfa, prefix = [[case for case in suite if case.kind == kind]
                            for kind in ("bpe", "dfa", "prefix")]
        for family in (bpe, dfa, prefix):
            with self.assertRaises(ValueError):
                family[0].validate(family[1].produce())
            with self.assertRaises(ValueError):
                family[0].check(family[1].prove())


if __name__ == "__main__":
    unittest.main()
