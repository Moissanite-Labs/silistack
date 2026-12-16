"""Transport, framing and witness tests independent of the corruption count."""

import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from records import MAX_LINE, check_line, encode, verify
from traces import replay
from witnesses import accounting, collision, missing_copy, premature_eviction


class Records(unittest.TestCase):
    def test_json_types_and_keys(self):
        reference = {"index": 0, "n": 1}
        check_line(b'{"n":1, "index":0}\n', reference)
        for raw in [b'{"index":0,"n":1,"n":1}', b'{"n":1}', b'{"index":0,"n":1,"x":0}',
                    b'{"index":false,"n":1}', b'{"index":0,"n":true}', b'null',
                    b'{"index":0,"n":1e0}', b'{"index":0,"n":1.0}', b'NaN', b'Infinity',
                    b'[', b'\x80', b'[' * 4096 + b']' * 4096, b' ' * MAX_LINE]:
            with self.assertRaises(ValueError):
                check_line(raw + b"\n", reference)

    def test_whole_stream(self):
        cases = [{"index": 0}, {"index": 1}]
        a, b = map(encode, cases)
        self.assertEqual(verify(io.BytesIO(a + b), cases), 2)
        for raw in (a, b, a + b + b, a + a, b + a, (a + b)[:-1], a + b + b"\n"):
            with self.assertRaises(ValueError):
                verify(io.BytesIO(raw), cases)

    def test_refcounts_and_physical_copy(self):
        steps = list(replay(8, 0))
        self.assertEqual(len(steps), 30)
        self.assertEqual(sum(row["copy"] is not None for row in steps), 3)
        for prev, curr in zip(steps, steps[1:]):
            before, after = prev["state"], curr["state"]
            if curr["copy"]:
                p, new = curr["copy"]
                actor = curr["event"][1]
                self.assertGreaterEqual(before["refs"][p], 2)
                self.assertEqual(after["refs"][p], before["refs"][p] - 1)
                self.assertEqual(after["pages"][p], before["pages"][p])
                self.assertEqual(after["tables"][actor][-1], new)
                self.assertIn(new, before["free"])
        self.assertEqual(steps[-1]["state"]["used"], [])

    def test_obstructions(self):
        self.assertEqual(missing_copy()["scores_before_after"], [6, -4])
        self.assertEqual(premature_eviction()["live_refs"], 1)
        self.assertEqual(accounting()["double_release"], 3)
        witness = collision()
        self.assertEqual(witness["tag"], 132)
        self.assertNotEqual(*witness["chains"])
        self.assertEqual(witness["exact_tables"], {"first": [0, 1], "second": [2, 3]})


if __name__ == "__main__":
    unittest.main()
