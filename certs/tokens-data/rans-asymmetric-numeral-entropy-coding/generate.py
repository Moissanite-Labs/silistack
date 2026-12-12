"""Construct the evidence and the exact bytes counted in the separation tests."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import bounds
from rans import L, Table, compress, decompress


def require(test, message):
    if not test:
        raise ValueError(message)


def state_laws():
    partitions, windows = [], []
    for m in range(17):
        total = 1 << m
        f = (1,) * total if m < 2 else (1, total // 2 - 1, total // 2)
        table = Table(f)
        # Test the inverse on a whole residue period at a large quotient.
        base = (1 << 128) * total
        for r in range(total):
            s, z = table.decode(base + r)
            require(table.encode(z, s) == base + r, "right inverse")
        for s, freq in enumerate(f):
            for u in range(freq):
                x = (1 << 128) * freq + u
                require(table.decode(table.encode(x, s)) == (s, x), "left inverse")
        partitions.append({"frequencies": f, "edges": table.c, "quotient": 1 << 128})
        for d in (8, 16):
            limits = table.window(d)
            for s, (lo, stop) in enumerate(limits):
                values = [table.encode(z, s) for z in (lo-1, lo, stop-1, stop)]
                require(values[0] < L <= values[1] <= values[2] < L << d <= values[3],
                        "incorrect preimage")
            windows.append({"m": m, "digit_bits": d, "intervals": limits})
    return partitions, windows


def threshold_error(bits, late):
    """Replay a faulty encoder, then use the ordinary decoder."""
    model = Table((1, 1))
    b = 1 << bits
    t = model.window(bits)[0][1]
    x = t if late else t - 1
    source = [0, 1] if late else [1, 0]
    states, stack = [x], []
    for s in reversed(source):
        while x >= t + (1 if late else -1):
            x, digit = divmod(x, b)
            stack.append(digit)
        x = model.encode(x, s)
        states.append(x)
    digits = stack.copy()
    decoded = []
    for _ in source:
        s, x = model.decode(x)
        decoded.append(s)
        while x < L:
            x = b * x + stack.pop()
    require(decoded != source, "fault did not change stream")
    return {"digit_bits": bits, "source": source, "states": states,
            "emitted": digits, "decoded": decoded}


def obstructions():
    try:
        Table((2, 0))
    except ValueError:
        pass
    else:
        raise ValueError("accepted empty slot")
    large = Table((1, 2 * L - 1))
    failures = []
    for d in (8, 16):
        x = (L << d) // 2
        attempts = []
        while True:
            y = large.encode(x, 0)
            require(not L <= y < L << d, "unexpected admissible input")
            attempts.append(y)
            if x == 0:
                break
            x >>= d
        failures.append({"digit_bits": d, "encoded_attempts": attempts})
    return {"zero_frequency": {"frequencies": [2, 0], "slot": [2, 2]},
            "oversized_total": failures,
            "early": [threshold_error(d, False) for d in (8, 16)],
            "late": [threshold_error(d, True) for d in (8, 16)],
            "binary32": bounds.collapse()}


def ratio(p, q):
    r = Fraction(p, q)
    return [r.numerator, r.denominator]


def rate_bounds():
    """Upper-bound emitted bits for any ordering with the given histogram."""
    rows = []
    for frequencies in ((31, 1), (62, 1, 1)):
        table = Table(frequencies)
        product = Fraction(1)
        for i, f in enumerate(table.f):
            factor = Fraction(table.total * (L + table.c[i]), L * f)
            product *= factor ** f
        block = product ** (65536 // table.total)
        upper = (block.numerator // block.denominator).bit_length()
        rows.append({"frequencies": frequencies, "reference_symbols": 65536,
                     "payload_upper": upper, "header_max": 32 + 16 * 64})
    return rows


def streams(files):
    # Odd multiplication permutes 16-bit indices. The histogram is exact.
    order = [(40503 * i + 2333) & 65535 for i in range(65536)]
    specs = [
        ("binary", (31, 1), [int(j < 2048) for j in order]),
        ("ternary", (62, 1, 1), [int(j < 2048) + int(j < 1024) for j in order]),
        ("comparison", (15, 1), [int(j < 4096) for j in order]),
        ("rare", (31, 1), [1] * 4096),
    ]
    records, gains = {}, {}
    for name, f, source in specs:
        model = Table(f)
        for d in (8, 16):
            for lanes in ((1, 16) if name == "binary" else (16,)):
                key = f"{name}-{d}-{lanes}"
                frame = compress(model, source, d, lanes)
                require(decompress(model, frame, d, lanes) == source, "round trip")
                files[key + ".rans.hex"] = (frame.hex("\n", -32) + "\n").encode("ascii")
                bits = len(frame) * 8
                records[key] = {"frequencies": f, "symbols": len(source),
                                "bits": bits, "bits_per_symbol": ratio(bits, len(source))}
                if name in ("binary", "ternary"):
                    require(4 * bits < len(source), "quarter-bit bound")
                    prefix = len(source) + (2048 if name == "ternary" else 0)
                    gains[key] = {"prefix_bits": prefix, "gain": ratio(prefix, bits)}
    return records, gains


def scheduling():
    model = Table((3, 2, 1, 2))
    sizes = (0, 1, 15, 16, 17, 255, 4099)
    cases = []
    for d in (8, 16):
        for n in sizes:
            source = [(i ^ (i >> 3) ^ (i >> 6)) & 3 for i in range(n)]
            frame = compress(model, source, d, 16)
            require(decompress(model, frame, d, 16) == source, "interleaving")
            single = [compress(model, source[i::16], d) for i in range(16)]
            joined = (n.to_bytes(4, "little") + b"".join(v[4:12] for v in single)
                      + b"".join(v[12:] for v in single))
            require(frame == joined, "lane dependence")
            cases.append({"digit_bits": d, "symbols": n, "sha256": sha256(frame).hexdigest()})
    return cases


def generate():
    files = {}
    partitions, windows = state_laws()
    frames, gains = streams(files)
    proofs = {"bijection": partitions, "normalisation": windows, "round_trip": frames,
              "interleaving": scheduling(), "prefix": bounds.bounds(),
              "rate_bound": rate_bounds(), "separation": gains}
    cert = {"theorems": proofs, "counterexamples": obstructions()}
    files["certificates.json"] = (json.dumps(cert, sort_keys=True, indent=2) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    check = parser.parse_args().check
    files = generate()
    data = ROOT / "data"
    if not check:
        data.mkdir(exist_ok=True)
    manifest = "".join(f"{sha256(v).hexdigest()}  data/{k}\n" for k, v in sorted(files.items()))
    outputs = {data / name: blob for name, blob in files.items()}
    outputs[ROOT / "SHA256SUMS"] = manifest.encode()
    for path, blob in outputs.items():
        if check:
            require(path.read_bytes() == blob, f"regeneration mismatch in {path.name}")
        else:
            path.write_bytes(blob)
    require({p.name for p in data.iterdir()} == files.keys(), "unexpected data inventory")
    print(f"{len(files)} files and manifest {'reproduced' if check else 'written'}")


if __name__ == "__main__":
    main()
