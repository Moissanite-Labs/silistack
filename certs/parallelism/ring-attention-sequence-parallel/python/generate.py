"""Produce the deterministic corpus. Verification uses separate programs."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def attention_cases():
    for p_count in (2, 3, 4, 5, 8, 16):
        block = dim = 3
        n = block * p_count
        values = [[Fraction((j * (c + 3) + c * c + 1) % 23 - 11,
                            1 + (j + 5 * c) % 7) for c in range(dim)]
                  for j in range(n)]
        weights, dense, maxima, masses = [], [], [], []
        for i in range(n):
            row, materialized = [], []
            for j in range(n):
                den = 2 + (3 * i + j) % 10
                a = 1 + Fraction((i * j + 7 * i + 3 * j) % den, den)
                exponent = (11 * i + 5 * j + i * j) % 19 - 9
                row.append([a.numerator, a.denominator, exponent])
                materialized.append(a * Fraction(2) ** exponent)
            total = sum(materialized)
            outputs = [sum(w * v[c] for w, v in zip(materialized, values)) / total
                       for c in range(dim)]
            weights.append(row)
            dense.append(list(map(str, outputs)))
            maxima.append(max(term[2] for term in row))
            masses.append(str(total / Fraction(2) ** maxima[-1]))
        yield dict(P=p_count, B=block, d=dim, bytes=2,
                   visits=[[(p - t) % p_count for t in range(p_count)]
                           for p in range(p_count)],
                   weights=weights, values=[list(map(str, v)) for v in values],
                   dense=dense, max_exp=maxima, scaled_mass=masses,
                   kv_peak=8 * block * dim, kv_full=4 * n * dim)


def causal_cases():
    for devices in (2, 3, 4, 5, 8, 16, 32):
        for block in (2, 6, 16, 64, 256):
            n = devices * block
            mean = block * (n + 1) // 2
            naive = [p * block**2 + block * (block + 1) // 2
                     for p in range(devices)]
            stripes = {}
            for width in range(1, block + 1):
                if block % width == 0:
                    # Arithmetic progression of loads, centered at the mean.
                    step = block * width
                    stripes[str(width)] = [
                        mean + (2 * p + 1 - devices) * step // 2
                        for p in range(devices)]
            yield dict(P=devices, B=block, naive=naive, mean=mean,
                       ratio=str(Fraction(naive[-1], mean)),
                       limit=str(2 - Fraction(1, devices)),
                       zigzag=[mean] * devices, variance=0, stripes=stripes,
                       zigzag_local=block * (block + 1) // 2,
                       zigzag_remote=block**2 // 2,
                       dead_by_round=list(range(devices)),
                       dead_count=devices * (devices - 1) // 2,
                       dead_share_all=str(Fraction(devices - 1, 2 * devices)),
                       dead_share_remote="1/2")


def overlap_cases():
    for rate, bandwidth, size in ((240 * 10**12, 400 * 10**9, 2),
                                  (250 * 10**12, 480 * 10**9, 2),
                                  (123 * 10**12, 448 * 10**9, 4),
                                  (81 * 10**12, 500 * 10**9, 1),
                                  (9, 10, 2)):
        threshold = Fraction(size * rate, 2 * bandwidth)
        floor = int(threshold)
        for block in sorted({1, floor - 1, floor, floor + 1, 2 * floor + 2}):
            if block > 0:
                for dim in (1, 64, 128, 257):
                    flops = 4 * block**2 * dim
                    volume = 2 * block * dim * size
                    yield dict(F=rate, beta=bandwidth, elem=size, d=dim, B=block,
                               flops=flops, volume=volume,
                               compute=str(Fraction(flops, rate)),
                               transfer=str(Fraction(volume, bandwidth)),
                               threshold=str(threshold), overlap=block >= threshold)


def positive_normal(x):
    """Round a small, positive rational to the nearest binary32 grid point."""
    for e in range(-4, 4):
        if Fraction(2)**e <= x < Fraction(2)**(e + 1):
            unit = Fraction(2)**(e - 23)
            significand = round(x / unit)  # exact ties to even
            bits = (e + 126) * 2**23 + significand
            return significand * unit, f"0x{bits:08x}"
    raise ValueError("outside the witness range")


def binary32_cases():
    weights, values = [1, 1, 4], [1, 4, 7]
    exact = Fraction(sum(x * w for x, w in zip(values, weights)), sum(weights))
    outputs, bits = [], []
    for p in range(3):
        mass, out = weights[p], values[p]
        for t in (1, 2):
            r = (p - t) % 3
            new = mass + weights[r]
            left, _ = positive_normal(Fraction(mass, new))
            right, _ = positive_normal(Fraction(weights[r], new))
            a, _ = positive_normal(left * out)
            b, _ = positive_normal(right * values[r])
            out, code = positive_normal(a + b)
            mass = new
        outputs.append(out)
        bits.append(code)
    codes = [int(s, 16) for s in bits]
    yield dict(weights=weights, values=values, exact=str(exact), bits=bits,
               ulp_span=max(codes) - min(codes),
               relative_span=str((max(outputs) - min(outputs)) / exact))


def corpus():
    sources = {"ring": attention_cases, "causal": causal_cases,
               "overlap": overlap_cases, "binary32": binary32_cases}
    files = {}
    for name, generate in sorted(sources.items()):
        lines = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                 for row in generate())
        files[f"data/{name}.jsonl"] = "".join(lines).encode("ascii")
    manifest = "".join(f"{hashlib.sha256(body).hexdigest()}  {name}\n"
                       for name, body in files.items())
    files["SHA256SUMS"] = manifest.encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true",
                        help="regenerate all records and the checksum manifest")
    args = parser.parse_args()
    expected = corpus()
    if args.write:
        (ROOT / "data").mkdir(exist_ok=True)
        for name, body in expected.items():
            (ROOT / name).write_bytes(body)
    names = {p.relative_to(ROOT).as_posix() for p in (ROOT / "data").glob("*.jsonl")}
    if names != set(expected) - {"SHA256SUMS"}:
        raise SystemExit("unexpected or missing dataset")
    for name, body in expected.items():
        if (ROOT / name).read_bytes() != body:
            raise SystemExit(f"reproduction failed for {name}")
    print("corpus PASS", *(f"{k}={len(v.splitlines())}" for k, v in expected.items()))


if __name__ == "__main__":
    main()
