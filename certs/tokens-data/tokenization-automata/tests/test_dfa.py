"""Cross-check the byte automata against regular expressions and forward search."""

from itertools import product
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bpe import example
from dfa import DFA, TokenTransducer, grammars, obstructions, vocabulary


def forward_live(machine, q):
    """Independent forward closure from one state."""
    reached = {q}
    while True:
        extended = reached.union(*(machine.table[p] for p in reached))
        if extended == reached:
            return bool(machine.finals & reached)
        reached = extended


class GrammarTests(unittest.TestCase):
    def test_exhaustive_small_alphabets(self):
        specs = {
            "json_number": (rb"-?(0|[1-9][0-9]*)(\.[0-9]+)?([Ee][+-]?[0-9]+)?",
                            b"01-.+Ee\x00", 5),
            "arithmetic": (rb"(0|[1-9][0-9]*)([+*-](0|[1-9][0-9]*))*",
                           b"01*+- ", 5),
            "bounded_identifier": (
                b"|".join(rb"\(" * i + rb"[a-zA-Z_][a-zA-Z_0-9]*" + rb"\)" * i
                          for i in range(4)), b"(_a1)", 6),
        }
        for key, machine in grammars().items():
            pattern, alphabet, limit = specs[key]
            regex = re.compile(pattern)
            for length in range(limit + 1):
                for letters in product(alphabet, repeat=length):
                    data = bytes(letters)
                    self.assertEqual(machine.accepts(data), regex.fullmatch(data) is not None,
                                     (key, data))

    def test_longer_strings(self):
        cases = {
            "json_number": ([b"-0.123e+4", b"0E-012", b"-9007199254740993"],
                            [b"-00.12e+4", b"-0.1e++4", b"1e2.34", b"1\xff"]),
            "arithmetic": ([b"700+25*10-0", b"0*0-0+0"],
                           [b"700+25*010", b"17+2**3", b"12-34+"]),
            "bounded_identifier": ([b"(((Z9_y)))", b"((__42))", b"_"],
                                   [b"((((a))))", b"(((x))", b"((x)y)", b"x\xc3\xa9"]),
        }
        for key, machine in grammars().items():
            accepted, rejected = cases[key]
            for data in accepted:
                self.assertTrue(machine.accepts(data), data)
            for data in rejected:
                self.assertFalse(machine.accepts(data), data)

    def test_all_mask_bits_and_composition(self):
        tokens = vocabulary()
        for machine in grammars().values():
            cert = machine.certificate(tokens)
            machine.verify(tokens, cert)
            live = [forward_live(machine, q) for q in range(len(machine.table))]
            self.assertEqual(live, cert["live"])
            self.assertEqual(live, machine.token_live(tokens))
            for q, mask in enumerate(cert["masks"]):
                self.assertLess(mask, 1 << len(tokens))
                self.assertEqual(machine.run(q, b""), q)
                for i, token in enumerate(tokens):
                    end = cert["lift"][q][i]
                    for j in range(len(token) + 1):
                        prefix = machine.run(q, token[:j])
                        self.assertEqual(machine.run(prefix, token[j:]), end)
                    self.assertEqual((mask >> i) & 1, live[end])

    def test_constrained_bpe_decoding(self):
        machine = grammars()["json_number"]
        model = example()
        tokens = tuple(model.decode([t]) for t in range(256 + len(model.pairs)))
        transducer = TokenTransducer(machine, tokens, machine.certificate(tokens))
        for size in range(5):
            for word in product(b"01.e+-", repeat=size):
                data = bytes(word)
                ids = model.encode(data)
                if machine.accepts(data):
                    self.assertEqual(transducer.decode(ids), data)
                else:
                    with self.assertRaises(ValueError):
                        transducer.decode(ids)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            transducer.decode(model.encode(b"1e+"))
        with self.assertRaisesRegex(ValueError, "dead"):
            transducer.decode(model.encode(b"01"))

    def test_transducer_proof_and_bounds(self):
        machine, vocab = grammars()["json_number"], vocabulary()
        cert = machine.certificate(vocab)
        decoder = TokenTransducer(machine, vocab, cert)
        cert["masks"][0] = 0
        cert["lift"][0][49] = 9
        self.assertEqual(decoder.decode([49]), b"1")
        with self.assertRaises(ValueError):
            TokenTransducer(machine, vocab, cert)
        for q, t in ((0, -1), (0, True), (-1, 0), (0, len(vocab)), (10, 1)):
            with self.assertRaises(ValueError):
                decoder.step(q, t)

    def test_obstructions(self):
        evidence = obstructions()
        machine = grammars()["json_number"]
        tokens = vocabulary()
        cert = machine.certificate(tokens)
        self.assertEqual(evidence["trace"], [0, 3, 6, 7, 9])
        self.assertEqual(evidence["correct_mask"] ^ evidence["forged_mask"],
                         1 << tokens.index(b"1e+-"))
        self.assertNotIn(evidence["trace"][-2], machine.finals)
        self.assertTrue(machine.accepts(b"1e+" + b"0"))
        self.assertFalse(machine.accepts(b"1e+" + b"-"))
        self.assertFalse(machine.token_live([b"1e+", b"."])[7])
        for token in (b"1e+-", b"1e+"):
            bad = cert["masks"].copy()
            bad[0] ^= 1 << tokens.index(token)
            with self.assertRaises(ValueError):
                machine.verify(tokens, dict(cert, masks=bad))


class CertificateTests(unittest.TestCase):
    def test_cycles_start_and_unreachable_states(self):
        # States 1 and 2 form a closed cycle. State 0 accepts but is unreachable
        # from the start. State 3 loops except on byte 0, which accepts.
        machine = DFA([[0] * 256, [2] * 256, [1] * 256,
                       [4] + [3] * 255, [1] * 256], 3, [0, 4])
        tokens = [b"a", b"\x00", b"a\x00", b"\x00a"]
        cert = machine.certificate(tokens)
        machine.verify(tokens, cert)
        self.assertEqual(cert["distance"], [0, -1, -1, 1, 0])
        self.assertEqual(cert["masks"], [15, 0, 0, 7, 0])
        self.assertTrue(machine.accepts(tokens[2]))
        with self.assertRaises(ValueError):
            machine.verify(tokens, dict(cert, distance=[0, 2, 1, 1, 0],
                                        live=[True] * 5))

    def test_no_finals_and_empty_vocab(self):
        for finals in [[], [0]]:
            machine = DFA([[0] * 256], 0, finals)
            for tokens in [[], [b"a"]]:
                cert = machine.certificate(tokens)
                machine.verify(tokens, cert)
                self.assertEqual(machine.token_live(tokens), [bool(finals)])
                self.assertEqual(cert["masks"], [len(tokens) if finals else 0])

    def test_invalid_input(self):
        rows = [[0] * 256]
        args = [(rows, True, []), (rows, -1, []), (rows, 0, [1]),
                (rows, 0, [0, False]), ([], 0, []), ([[0] * 255], 0, []),
                ([[False] * 256], 0, []), ([[-1] * 256], 0, [])]
        for params in args:
            with self.assertRaises(ValueError):
                DFA(*params)
        machine = DFA(rows, 0, [0])
        for tokens in [[b""], [b"a", b"a"], ["a"], [42], [bytearray(b"x")]]:
            with self.assertRaises(ValueError):
                machine.certificate(tokens)
        for q, data in [(-1, b""), (True, b"x"), (1, b""), (0, "x")]:
            with self.assertRaises(ValueError):
                machine.run(q, data)

    def test_invalid_certificates(self):
        machine = DFA([[0] * 256], 0, [0])
        tokens = [b"a"]
        cert = machine.certificate(tokens)
        corruptions = [
            {"live": [1]}, {"live": (True,)}, {"live": []}, {"lift": [[False]]},
            {"distance": [False]}, {"distance": [-1]}, {"masks": [3]},
            {"masks": [True]}, {"masks": [-1]}, {"lift": [[0, 0]]}, {"extra": []},
        ]
        for changes in corruptions:
            with self.assertRaises(ValueError):
                machine.verify(tokens, dict(cert, **changes))


if __name__ == "__main__":
    unittest.main()
