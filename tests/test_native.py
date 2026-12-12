"""Bitwise comparisons on forced ISA paths and a separate scalar-only build."""

from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bpe
import dfa
from native import BUILD, Kernels, NAMES, Size, U8, U32, U64


def classify(data):
    return bytes(1 if 48 <= x <= 57 else
                 2 if 65 <= x <= 90 or 97 <= x <= 122 else
                 4 if x in b" \t\n\r" else 8 if x >= 128 else 0 for x in data)


def words(mask, width):
    return [(mask >> (64 * i)) & ((1 << 64) - 1) for i in range(width)]


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Kernels()
        cls.scalar = Kernels(BUILD / "scalar.so")
        cls.paths = [(cls.native, i) for i in cls.native.paths] + [(cls.scalar, 0)]

    def test_dispatch_and_bounds(self):
        self.assertIn(0, self.native.paths)
        self.assertEqual(self.scalar.paths, (0,))
        for isa in (1, 2, -1, 3):
            with self.assertRaises(RuntimeError):
                self.scalar.scan(isa, b"a")
            with self.assertRaises(RuntimeError):
                self.scalar.encode(isa, b"aa", [(97, 97)])
            with self.assertRaises(RuntimeError):
                self.scalar.intersect(isa, [1], [0])
        lib = self.native.lib
        self.assertEqual(lib.tc_encode(0, None, 0, None, 0, None, None), 1)
        self.assertEqual(lib.tc_scan(0, None, 1, None), 1)
        self.assertEqual(lib.tc_and(0, None, None, 1, None), 1)
        table, flag, data = (U32 * 256)(), U8(1), U8(1)
        for offsets in ((0, 0), (1, 1)):
            self.assertEqual(lib.tc_dfa(table, 1, flag, data, (Size * 2)(*offsets), 1,
                                        U8(), U32(), U64()), 1)
        for bad_target, bad_final in [(1, 0), (0, 2)]:
            table[0], flag.value = bad_target, bad_final
            self.assertEqual(lib.tc_dfa(table, 1, flag, data, (Size * 2)(0, 1), 1,
                                        U8(), U32(), U64()), 1)

    def test_byte_lanes_and_tail(self):
        rng = Random(718)
        for size in [*range(97), 255, 256, 257, 4097]:
            data = rng.randbytes(size)
            for lib, isa in self.paths:
                self.assertEqual(lib.scan(isa, data), classify(data))
        for offset in range(32):
            data = bytes(offset) + bytes(range(256))
            for lib, isa in self.paths:
                self.assertEqual(lib.scan(isa, data), classify(data))

    def compare_ids(self, model, data):
        expected = model.certificate(data)
        for lib, isa in self.paths:
            ids = lib.encode(isa, data, model.pairs)
            self.assertEqual(ids, expected, (NAMES[isa], data[:32], len(data)))
            self.assertEqual(model.decode(ids), data)

    def test_all_bpe_fixtures(self):
        model = bpe.example()
        for sample in bpe.samples():
            self.compare_ids(model, sample)

    def test_pair_lanes_and_tail(self):
        model = bpe.example()
        for i in range(65):
            self.compare_ids(model, b"x" * i + b"abc the\0\xff\0" + b"a" * (i % 19))
        # Exercise every base-pair key, including 65535, with a unique rank.
        model = bpe.BPE(product(range(256), repeat=2))
        data = b"".join(bytes(pair) for pair in model.pairs)
        expected = model.encode(data)
        for lib, isa in self.paths:
            self.assertEqual(lib.encode(isa, data, model.pairs), expected)

    def test_order_and_arbitrary_merge_graphs(self):
        rng = Random(367)
        for i in range(60):
            base = list(product(range(3), repeat=2))
            rng.shuffle(base)
            rules = base[:i % 10]
            while rules and len(rules) < 40:
                prev = rng.randrange(256, 256 + len(rules))
                other = rng.choice([prev, 0, 1, 2, rng.randrange(256, 256 + len(rules))])
                pair = (prev, other) if rng.randrange(2) else (other, prev)
                if pair not in rules:
                    rules.append(pair)
            model = bpe.BPE(rules)
            self.compare_ids(model, bytes(rng.choices(range(3), k=113)))
            self.compare_ids(model, bytes(i * 3))

    def test_invalid_tables_rejected_even_on_empty_input(self):
        for rules in ([(256, 0)], [(257, 1), (256, 1)], [(1, 1), (1, 1)],
                      [(1, 2), (256, 2), (256, 2)], [(0, 2**32 - 1)]):
            for lib, isa in self.paths:
                with self.assertRaises(ValueError):
                    lib.encode(isa, b"", rules)

    def compare_dfa(self, machine, tokens):
        proof = machine.certificate(tokens)
        machine.verify(tokens, proof)
        reference = {k: proof[k] for k in ("live", "lift", "masks")}
        for lib in (self.native, self.scalar):
            self.assertEqual(lib.dfa(machine, tokens), reference)
        width = (len(tokens) + 63) // 64
        # Intersect each valid-token row with an independent candidate set.
        candidate = int.from_bytes(b"\x55\xf0\x3c\x9b\xff\x00\x80\x01" * width, "little")
        for mask in proof["masks"]:
            for lib, isa in self.paths:
                result = lib.intersect(isa, words(mask, width), words(candidate, width))
                self.assertEqual(result, words(mask & candidate, width))

    def test_lift_live_and_filter(self):
        model = bpe.example()
        expansions = tuple(model.decode([i]) for i in range(len(model.pairs) + 256))
        for machine in dfa.grammars().values():
            self.compare_dfa(machine, dfa.vocabulary())
            self.compare_dfa(machine, expansions)
        number = dfa.grammars()["json_number"]
        for size in (0, 1, 7, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1025):
            self.compare_dfa(number, tuple(str(i).encode() for i in range(size)))
        for final in ([], [1], [0, 1, 2]):
            self.compare_dfa(dfa.DFA([[1] * 256, [0] * 256, [2] * 256], 2, final),
                             dfa.vocabulary())

    def test_generated_automata(self):
        rng = Random(127)
        for n in (3, 8, 21, 34):
            # Transitions may lead into a closed nonaccepting component.
            rows = [[rng.randrange(0 if q < n // 2 else n // 2, n)
                     for _ in range(256)] for q in range(n)]
            machine = dfa.DFA(rows, 1, [0])
            vocab = [i.to_bytes(2, "little") + rng.randbytes(i % 13) for i in range(317)]
            self.compare_dfa(machine, vocab)

    def test_mask_bit_identity(self):
        rng = Random(314)
        for count in [*range(33), 127, 512, 1025]:
            a = [rng.getrandbits(64) for _ in range(count)]
            b = [rng.getrandbits(64) for _ in range(count)]
            for lib, isa in self.paths:
                self.assertEqual(lib.intersect(isa, a, b), [x & y for x, y in zip(a, b)])
                self.assertEqual(lib.intersect(isa, a, [(1 << 64) - 1] * count), a)


if __name__ == "__main__":
    unittest.main()
