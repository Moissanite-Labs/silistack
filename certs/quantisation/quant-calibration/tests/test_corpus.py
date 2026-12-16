from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import corpus


class CorpusTests(unittest.TestCase):
    def test_bytes(self):
        expected = "".join(corpus.generated()).encode("utf-8")
        self.assertEqual(corpus.DEFAULT.read_bytes(), expected)

    def test_counts(self):
        actual = corpus.verify_file(corpus.DEFAULT, corpus.native.library())
        self.assertEqual(actual, {"hessian": 6, "gauge": 6, "lattice": 9, "ternary": 5})

    def test_strict_json(self):
        for text in ('{"a":1,"a":2}', '{"a":{"k":1,"k":1}}', '[0.5]', '1e2',
                     'NaN', 'Infinity', '-Infinity', '{}[]', ''):
            with self.assertRaises(ValueError):
                corpus.parse(text)
        for obj in (None, {}, [], {"kind": []}, {"kind": "unknown"}):
            with self.assertRaises(ValueError):
                corpus.check(obj)

    def test_bad_rationals(self):
        cases = {"lattice": "energy", "gauge": "step", "hessian": "damping"}
        for family, key in cases.items():
            r = next(corpus.FAMILIES[family].records())
            for value in ("1e999999999", "0/0", "0/1", "01", " 1", "-0", True, 1, [], None):
                with self.assertRaises(ValueError):
                    corpus.check(dict(r, **{key: value}))


if __name__ == "__main__":
    unittest.main()
