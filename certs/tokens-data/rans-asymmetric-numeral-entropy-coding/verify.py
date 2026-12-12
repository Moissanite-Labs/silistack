"""Check the mathematical claims and read every counted frame independently."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bounds import verify_bounds, verify_collapse

L = 65536
DATA = ROOT / "data"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def forbidden(_):
    raise ValueError("non-integer JSON number")


def parse(blob):
    result = json.loads(blob, parse_float=forbidden, parse_constant=forbidden)
    canonical = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
    require(canonical == blob, "ambiguous or non-canonical certificate")
    return result


def check_types(obj):
    if type(obj) is dict:
        for v in obj.values():
            check_types(v)
    elif type(obj) is list:
        for v in obj:
            check_types(v)
    else:
        require(type(obj) in (str, int), "invalid evidence type")


def check_partition(part, m):
    total = 2 ** m
    f = [1] * total if total <= 2 else [1, total // 2 - 1, total // 2]
    edges = [sum(f[:i]) for i in range(len(f) + 1)]
    require(part == {"edges": edges, "frequencies": f, "quotient": 2 ** 128},
            "wrong partition")
    require(edges[0] == 0 and edges[-1] == total, "wrong endpoints")
    # Slot (s,u) and state residue c+u have the same rank, for every quotient.
    for s, a in enumerate(f):
        require(edges[s+1] - edges[s] == a > 0, "gap or overlap")
        q = part["quotient"]
        for u in range(a):
            y = q * total + edges[s] + u
            v, r = y >> m, y & (total - 1)
            require(edges[s] <= r < edges[s+1] and v * a + r - edges[s] == q * a + u,
                    "state inverse")


def check_window(part, row, d):
    m = (sum(part["frequencies"])).bit_length() - 1
    intervals = []
    for f in part["frequencies"]:
        # Solve for the first and last possible quotients, inclusively.
        low_q, high_q = L >> m, ((L << d) - 1) >> m
        low, last = low_q * f, high_q * f + f - 1
        require((last + 1) == low << d and 1 <= low <= L, "non-unique reduction")
        require(last < 1 << 32, "state overflow")
        intervals.append([low, last + 1])
    require(row == {"digit_bits": d, "m": m, "intervals": intervals}, "wrong limits")


def check_obstructions(bad):
    require(bad.keys() == {"zero_frequency", "oversized_total", "early", "late", "binary32"},
            "counterexample inventory")
    verify_collapse(bad["binary32"])
    require(bad["zero_frequency"] == {"frequencies": [2, 0], "slot": [2, 2]}, "empty slot")
    late, early, oversized = [], [], []
    for d in (8, 16):
        b = 2 ** d
        t = b * L // 2
        late.append({"digit_bits": d, "source": [0, 1], "states": [t, b*L+1, 2*L],
                     "emitted": [1], "decoded": [0, L % 2]})
        early.append({"digit_bits": d, "source": [1, 0], "states": [t-1, L-2, 2*L-3],
                      "emitted": [b-1], "decoded": [1, (b*(L-1)-1) % 2]})
        # The last non-zero quotient is b/2 and would map to the excluded bL.
        quotients = [t // (b ** i) for i in range(16 // d + 2)]
        require(quotients[-2:] == [b // 2, 0], "oversized total admits a reduction")
        oversized.append({"digit_bits": d, "encoded_attempts": [2*L*z for z in quotients]})
    require(bad["early"] == early and bad["late"] == late, "threshold obstruction")
    require(bad["oversized_total"] == oversized, "oversized table obstruction")


def read_frame(blob, f, d, lanes, source):
    """Read by lane, scanning cumulative boundaries without an encoder or slot table."""
    width = d // 8
    cursor = 4 + lanes * 8
    require(len(blob) >= cursor and blob[:4] == pack("<I", len(source)), "length")
    edges = [sum(f[:j]) for j in range(len(f)+1)]
    for lane in range(lanes):
        header = 4 + 8 * lane
        y = int.from_bytes(blob[header:header+4], "little")
        count = int.from_bytes(blob[header+4:header+8], "little")
        end = cursor + count * width
        require(end <= len(blob), "truncated lane")
        for expected in source[lane::lanes]:
            require(L <= y < L << d, "unnormalised state")
            q, r = divmod(y, edges[-1])
            s = 0
            while r >= edges[s+1]:
                s += 1
            require(s == expected, "wrong symbol")
            y = q * f[s] + r - edges[s]
            while y < L:
                require(cursor < end, "refill underflow")
                y = y * 2**d + int.from_bytes(blob[cursor:cursor+width], "little")
                cursor += width
        require(y == L and cursor == end, "lane did not terminate exactly")
    require(cursor == len(blob), "trailing bytes")


def check_schedule(rows):
    expected = []
    for d in (8, 16):
        for n in (0, 1, 15, 16, 17, 255, 4099):
            headers, payloads = [], []
            for lane in range(16):
                y, payload = L, []
                for j in reversed(range(lane, n, 16)):
                    s = (j ^ (j // 8) ^ (j // 64)) % 4
                    f = (3, 2, 1, 2)[s]
                    while (y // f) >= (L << d) // 8:
                        payload.append((y % 2**d).to_bytes(d // 8, "little"))
                        y //= 2**d
                    y = (y // f) * 8 + (0, 3, 5, 6)[s] + y % f
                headers.append(pack("<II", y, len(payload)))
                payloads.extend(reversed(payload))
            digest = sha256(pack("<I", n) + b"".join(headers + payloads)).hexdigest()
            expected.append({"digit_bits": d, "symbols": n, "sha256": digest})
    require(rows == expected, "independent lane schedules disagree")


def fraction_pair(n, d):
    value = Fraction(n, d)
    return [value.numerator, value.denominator]


def check_rates(rows):
    require(len(rows) == 2, "rate bound inventory")
    for row, f in zip(rows, ([31, 1], [62, 1, 1])):
        require(row.keys() == {"frequencies", "reference_symbols", "payload_upper", "header_max"}
                and row["frequencies"] == f and row["reference_symbols"] == 65536
                and row["header_max"] == 1056, "rate bound assumptions")
        upper = row["payload_upper"]
        require(type(upper) is int and 0 < upper < 16384, "rate exponent")
        # Clear denominators before comparison. The common symbol costs
        # at most 32/31 and each singleton at most M*(L+c)/L in state ratio.
        num = 32 ** 63488
        den = 31 ** 63488
        for c in range(f[0], sum(f)):
            count = 65536 // sum(f)
            num *= (sum(f) * (65536 + c)) ** count
            den *= 65536 ** count
        require(den << (upper-1) <= num < den << upper, "invalid power bound")
        require(4 * (upper + row["header_max"]) < 65536, "rate bound too weak")


def check_streams(records, gains, files):
    checked, separation = {}, {}
    for name, f in (("binary", [31, 1]), ("ternary", [62, 1, 1]),
                    ("comparison", [15, 1]), ("rare", [31, 1])):
        if name == "rare":
            source = [1] * 4096
        else:
            # Independently invert the affine permutation used to place rare symbols.
            step = pow(40503, -1, L)
            source = [0] * L
            for j in range(L // sum(f) * (len(f)-1)):
                source[((j-2333)*step) % L] = 2 if len(f) == 3 and j < 1024 else 1
            histogram = [source.count(s) for s in range(len(f))]
            require([k * sum(f) for k in histogram] == [L * k for k in f], "histogram")
        for d in (8, 16):
            for lanes in ([1, 16] if name == "binary" else [16]):
                key = f"{name}-{d}-{lanes}"
                blob = files[key + ".rans"]
                read_frame(blob, f, d, lanes, source)
                bits = len(blob) * 8
                checked[key] = {"frequencies": f, "symbols": len(source),
                                "bits": bits, "bits_per_symbol": fraction_pair(bits, len(source))}
                if name in ("binary", "ternary"):
                    # With three symbols the two rarest are merged first.
                    prefix = len(source) + (source.count(1) + source.count(2) if len(f) == 3 else 0)
                    require(4 * bits < len(source) <= prefix, "false rate separation")
                    separation[key] = {"prefix_bits": prefix, "gain": fraction_pair(prefix, bits)}
                elif name == "comparison":
                    require(4 * bits > len(source), "unexpected comparison rate")
    require(records == checked and gains == separation, "incorrect measured rates")
    require(files.keys() == {k + ".rans" for k in checked}, "stream inventory")


def verify(cert, files):
    check_types(cert)
    require(cert.keys() == {"theorems", "counterexamples"}, "certificate inventory")
    proof = cert["theorems"]
    require(proof.keys() == {"bijection", "normalisation", "round_trip", "interleaving",
                             "prefix", "rate_bound", "separation"}, "theorem inventory")
    check_obstructions(cert["counterexamples"])
    verify_bounds(proof["prefix"])
    check_rates(proof["rate_bound"])
    partitions, windows = proof["bijection"], proof["normalisation"]
    require(len(partitions) == 17 and len(windows) == 34, "incomplete state evidence")
    for m, part in enumerate(partitions):
        check_partition(part, m)
        for i, d in enumerate((8, 16)):
            check_window(part, windows[2*m+i], d)
    check_schedule(proof["interleaving"])
    check_streams(proof["round_trip"], proof["separation"], files)


def load():
    files = {p.name: p.read_bytes() for p in DATA.iterdir()}
    manifest = "".join(f"{sha256(files[k]).hexdigest()}  data/{k}\n" for k in sorted(files))
    require((ROOT / "SHA256SUMS").read_bytes() == manifest.encode(), "bad manifest")
    cert = parse(files.pop("certificates.json"))
    frames = {}
    for name, text in files.items():
        require(name.endswith(".rans.hex"), "unexpected evidence file")
        raw = bytes.fromhex(text.decode("ascii"))
        canonical = b"".join(raw[i:i+32].hex().encode() + b"\n" for i in range(0, len(raw), 32))
        require(canonical == text, "non-canonical frame")
        frames[name.removesuffix(".hex")] = raw
    return cert, frames


def main():
    verify(*load())
    print("Verified 7 theorem families, 5 obstructions and 10 complete frames")


if __name__ == "__main__":
    main()
