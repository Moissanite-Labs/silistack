"""Fail closed on incomplete evidence, noncanonical files and malformed requests."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

from flashkv.cli import canonical, identical
from flashkv.native import ATTENTION, FWHT, PACK, DOT, binary, header


class Certificate(unittest.TestCase):
    def test_exact_bytes(self):
        valid = canonical({"denominator": "1/2", "mass": 1})
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "data"
            self.assertFalse(identical(path, valid))
            path.write_bytes(valid)
            self.assertTrue(identical(path, valid))
            link = Path(work) / "link"
            link.symlink_to(path)
            self.assertFalse(identical(link, valid))
            fifo = Path(work) / "pipe"
            os.mkfifo(fifo)
            self.assertFalse(identical(fifo, valid))
            failures = [b"", b" ", b"{}", valid + b"\n", valid.replace(b"1/2", b"2/4"),
                        valid.replace(b"1/2", b"0.5"), valid.replace(b'": 1', b'": true')]
            for payload in failures + [valid[:i] + valid[i+1:] for i in range(len(valid))]:
                path.write_bytes(payload)
                self.assertFalse(identical(path, valid))


@unittest.skipUnless(os.environ.get("KV_PROGRAM"), "set KV_PROGRAM to a compiled driver")
class Protocol(unittest.TestCase):
    def test_malformed(self):
        block = binary([0]*64)
        f = header(FWHT, 1, 64, 0)
        dot = header(DOT, 1, 64, 2) + block
        for data in (b"", b" ", f, f + block[:-1], f + block + b"\0",
                     header(0, 1, 64, 0) + block, header(5, 1, 64, 2) + block,
                     header(PACK, 1, 64, 3) + block, header(FWHT, 2, 64, 0) + block*2,
                     header(FWHT, 1, 63, 0) + block[:-4], header(PACK, 0, 128, 2),
                     header(ATTENTION, 1, 64, 16) + binary([1]) + block,
                     f + binary([float("nan")]) + block[4:],
                     f + binary([float("inf")]) + block[4:],
                     dot + binary([-1, 1]) + bytes(16), dot + binary([1, 1]) + bytes([3])*16):
            result = subprocess.run([os.environ["KV_PROGRAM"], "auto"], input=data,
                                    capture_output=True, timeout=10)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (2, b"", b""))
