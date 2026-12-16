"""Inject one fault at a time and require the intended diagnostic."""

from copy import deepcopy
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bounds
import rans
import verify


def rejected(reason, check, *args):
    try:
        check(*args)
    except ValueError as exc:
        if exc.args != (reason,):
            raise
        return 1
    raise RuntimeError(f"missed fault in {check.__name__}, expected {reason!r}")


def codec_vectors(codec):
    table = codec.Table((3, 2, 1, 2))
    verify.require(table.encode(5, 1) == 20, "encode residue")
    verify.require(table.decode(19) == (1, 4), "decode boundary")

    # The two inputs at the reduction decision are exactly t and t-1.
    # In the second case the first encoding gives 65536 + 511 = 66047.
    exact = codec.compress(codec.Table((1, 255)), [0])
    verify.require(exact == pack("<III", 1, 65536, 1) + b"\0", "at threshold")
    below = codec.compress(codec.Table((65025, 253, 258)), [2, 0])
    verify.require(below == pack("<III", 2, (1 << 24) - 1, 0), "below threshold")

    # Each symbol reduces to 1 and codes to 65536 + 255. The two
    # 16-bit remainders to refill are 255 then 0, in either radix.
    rare = codec.Table((255, 1, 65280))
    for d, payload in ((8, b"\0\xff\0\0"), (16, b"\xff\0\0\0")):
        expected = pack("<III", 2, 65791, 32 // d) + payload
        verify.require(codec.compress(rare, [1, 1], d) == expected, "digit order")
        verify.require(codec.decompress(rare, expected, d) == [1, 1], "refill")

    pair = codec.Table((1, 1))
    source = [1] + [0] * 15
    parallel = pack("<III", 16, 131073, 0) + pack("<II", 131072, 0) * 15
    verify.require(codec.compress(pair, source, 8, 16) == parallel, "lane encoding")
    verify.require(codec.decompress(pair, parallel, 8, 16) == source, "lane decoding")


def bound_vectors(module):
    half, delta = Fraction(1, 2), Fraction(1, 1 << 25)
    verify.require(module._rn32(half + delta) == (half, 0x3F000000), "even lower tie")
    verify.require(module._rn32(1 - delta) == (1, 0x3F800000), "even upper tie")
    verify.verify_collapse(module.collapse())
    verify.verify_bounds(module.bounds())


CODEC_FAULTS = (
    ("self.c[s] + u", "self.c[s] - u", "encode residue"),
    ("self.total * q", "(self.total - 1) * q", "encode residue"),
    ("bisect_right(self.c, r)", "bisect_right(self.c, r - 1)", "decode boundary"),
    ("q + r - self.c[s]", "q + r + self.c[s]", "decode boundary"),
    ("while z >= stop:", "while z > stop:", "reduction outside preimage"),
    ("while z >= stop:", "while z >= stop - 1:", "reduction outside preimage"),
    ("while z >= stop:", "if z >= stop:", "reduction outside preimage"),
    ("reversed(stack)", "stack", "digit order"),
    ('bits // 8, "little"', 'bits // 8, "big"', "digit order"),
    ("while z < L:", "while z <= L:", "digit underflow"),
    ("z << bits", "z << (bits - 1)", "unconsumed digits or incorrect terminal state"),
    ("source[i], i % lanes", "source[i], (i + 1) % lanes", "lane encoding"),
    ("lane = i % lanes", "lane = (i + 1) % lanes", "lane decoding"),
)
BOUND_FAULTS = (
    ("2 * rem > q", "2 * rem >= q", "even lower tie"),
    ("sig & 1", "sig & 0", "even upper tie"),
    ("Fraction(31, 32)", "Fraction(15, 16)", "wrong upper interval or collapse time"),
    ("- power.bit_length()", "- power.bit_length() + 1", "false entropy bracket"),
    ('"huffman_bits": 1', '"huffman_bits": 2', "wrong Huffman rate"),
)


def source_faults(module, check, faults):
    check(module)
    original = Path(module.__file__).read_text(encoding="utf-8")
    kills = 0
    with TemporaryDirectory() as directory:
        for i, (before, after, reason) in enumerate(faults):
            verify.require(original.count(before) == 1, f"ambiguous mutation site {before!r}")
            path = Path(directory) / f"variant_{i}.py"
            path.write_text(original.replace(before, after), encoding="utf-8")
            spec = spec_from_file_location(path.stem, path)
            variant = module_from_spec(spec)
            spec.loader.exec_module(variant)
            kills += rejected(reason, check, variant)
    return kills


def evidence_cases(cert, files):
    # Call the mathematical checks directly, bypassing the file manifest.
    proof = cert["theorems"]
    part = proof["bijection"][16]
    yield "wrong partition", verify.check_partition, dict(part, quotient=0), 16
    window = deepcopy(proof["normalisation"][-1])
    window["intervals"][0][1] -= 1
    yield "wrong limits", verify.check_window, part, window, 16
    rows = deepcopy(proof["interleaving"])
    rows[-1]["symbols"] -= 1
    yield "independent lane schedules disagree", verify.check_schedule, rows
    prefix = deepcopy(proof["prefix"])
    prefix["sources"][0]["lengths"][0] = 0
    yield "invalid lengths for the two leaves", verify.verify_bounds, prefix
    for name in ("early", "late"):
        bad = deepcopy(cert["counterexamples"])
        bad[name][0]["decoded"] = bad[name][0]["source"]
        yield "threshold obstruction", verify.check_obstructions, bad
    bad = deepcopy(cert["counterexamples"])
    bad["oversized_total"][0]["encoded_attempts"][-1] = 65536
    yield "oversized table obstruction", verify.check_obstructions, bad
    bad = deepcopy(cert["counterexamples"])
    bad["zero_frequency"]["slot"][1] += 1
    yield "empty slot", verify.check_obstructions, bad
    bad = deepcopy(cert["counterexamples"])
    bad["binary32"]["low_bits"][-1] -= 1
    yield "incorrect binary32 endpoint", verify.check_obstructions, bad
    rates = deepcopy(proof["rate_bound"])
    rates[1]["payload_upper"] -= 1
    yield "invalid power bound", verify.check_rates, rates
    gains = deepcopy(proof["separation"])
    gains["binary-8-16"]["gain"][0] += 1
    yield "incorrect measured rates", verify.check_streams, proof["round_trip"], gains, files


def stream_cases(files):
    for d in (8, 16):
        frame = files[f"rare-{d}-16.rans"]
        args = ([31, 1], d, 16, [1] * 4096)
        verify.read_frame(frame, *args)
        for index, reason in ((0, "length"), (4, "wrong symbol"), (6, "unnormalised state"),
                              (8, "lane did not terminate exactly"), (132, "wrong symbol")):
            damaged = bytearray(frame)
            damaged[index] ^= 1
            yield reason, verify.read_frame, damaged, *args
        yield "truncated lane", verify.read_frame, frame[:-1], *args
        yield "trailing bytes", verify.read_frame, frame + b"\0", *args


def guard_tests():
    for freq in ((), (2, 0), (3, -1), (True, 1)):
        rejected("positive integer frequencies required", rans.Table, freq)
    rejected("total must be a power of two", rans.Table, (2, 1))
    rejected("streaming requires M dividing L and byte or word digits",
             rans.Table((1, 131071)).window, 8)
    t = rans.Table((1, 1))
    rejected("invalid source symbol", rans.compress, t, [-1])
    rejected("incomplete header or invalid lane count", rans.decompress, t, b"")
    rejected("invalid initial state", rans.decompress, t, pack("<III", 1, 65535, 0))
    rejected("wrong payload size", rans.decompress, t, pack("<III", 1, 65536, 1))
    rejected("digit underflow", rans.decompress, t, pack("<III", 1, 65536, 0))
    rejected("unconsumed digits or incorrect terminal state", rans.decompress, t,
             pack("<III", 0, 65536, 1) + b"\0")
    rejected("invalid evidence type", verify.check_types, {"n": True})
    rejected("non-integer JSON number", verify.parse, b"1.0\n")
    rejected("ambiguous or non-canonical certificate", verify.parse, b'{"n":0,"n":1}')


def main():
    guard_tests()
    cert, files = verify.load()
    verify.verify(cert, files)
    source = source_faults(rans, codec_vectors, CODEC_FAULTS)
    source += source_faults(bounds, bound_vectors, BOUND_FAULTS)
    certificates = list(evidence_cases(cert, files))
    frames = list(stream_cases(files))
    evidence = sum(rejected(*case) for case in certificates)
    streams = sum(rejected(*case) for case in frames)
    total = len(CODEC_FAULTS) + len(BOUND_FAULTS) + len(certificates) + len(frames)
    killed = source + evidence + streams
    verify.require(killed == total, "incomplete mutation run")
    print(f"Python mutations killed {killed}/{total} "
          f"({source} source, {evidence} certificate, {streams} frame)")


if __name__ == "__main__":
    main()
