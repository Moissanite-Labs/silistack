import json
import tempfile
import unittest
from pathlib import Path

from speculative_certs import cli


class CommandTests(unittest.TestCase):
    def test_inputs(self):
        for law in ["", "1.0", "2/2", "-0,1", "1\n", "1,", "01", "١", "0/1,1",
                    "1/0", "1/2", "2,-1", " 1", "1e0", "+1"]:
            with self.assertRaises(ValueError):
                cli.vector(law)
        for bad in [["1"], ["1", "0,1"], ["1", "1", ""]]:
            with self.assertRaises(ValueError):
                cli.record(bad)
        proof = json.loads(cli.encode(["0,1", "1,0", "0,1"]))
        self.assertEqual(proof["output"], ["0", "1"])
        self.assertEqual(proof["first"]["alpha"], "0")
        self.assertEqual(proof["alpha"], "1")
        self.assertEqual(proof["tv"], "0")

    def test_omissions_and_extra_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "proof"
            for laws in [[], ["1/2,1/2", "0,1"]]:
                data = cli.encode(laws)
                path.write_bytes(data)
                cli.check(path, data)
                for invalid in [b"", b"null", data[:-1], data + b"\n",
                                b'{"p":0,' + data[1:], data.replace(b'"0"', b'0')]:
                    path.write_bytes(invalid)
                    with self.assertRaises(ValueError):
                        cli.check(path, data)
                obj = json.loads(data)

                def remove_fields(item):
                    if isinstance(item, list):
                        for value in item:
                            remove_fields(value)
                    if isinstance(item, dict):
                        for key in list(item):
                            value = item.pop(key)
                            path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
                            with self.assertRaises(ValueError):
                                cli.check(path, data)
                            item[key] = value
                            remove_fields(value)

                remove_fields(obj)
