"""Build canonical JSONL from dense attention and closed-form work and cost laws."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parents[1]


def attention():
    for p, b in ((1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (8, 4), (16, 2)):
        indices = range(p * b)
        values = [[Q((7*j + 3) % 19 - 9, j % 5 + 1), Q((j*j + 3*j) % 23 - 11, 7)]
                  for j in indices]
        exponent = [[(11*i + 17*j + i*j) % 65 - 32 for j in indices] for i in indices]
        scale = [[Q(1 + (i + j*j) % 13, 1 + (5*i + j) % 11) for j in indices]
                 for i in indices]
        rows = []
        for i in indices:
            w = [scale[i][j] * Q(2) ** exponent[i][j] for j in range(i + 1)]
            z = sum(w)
            s = [sum(wj * v[c] for wj, v in zip(w, values)) for c in range(2)]
            rows.append(dict(s=list(map(str, s)), z=str(z), o=[str(x / z) for x in s]))
        for layout in ("contiguous", "zigzag", "striped"):
            yield dict(p=p, layout=layout, v=[list(map(str, row)) for row in values],
                       e=exponent, a=[list(map(str, row)) for row in scale], rows=rows)


def work():
    for p in (1, 2, 3, 4, 5, 7, 8, 16, 32, 64):
        for b in (2, 4, 6, 10):
            yield dict(p=p, n=p*b,
                       contiguous=[(2*r + 1) * b*b // 2 for r in range(p)],
                       zigzag=[p * b*b // 2] * p,
                       striped=[p * b*(b-1)//2 + (r+1)*b for r in range(p)],
                       overhead=str(Q(2*p - 1, p)), idle=str(Q(p - 1, 2*p - 1)))


def overlap():
    for p in (2, 4, 8, 16, 64):
        for d, kv, size, bw, rate in ((128, 128, 2, 500*10**9, 256*10**12),
                                      (1024, 128, 2, 300*10**9, 100*10**12),
                                      (256, 64, 4, 400*10**9, 80*10**12)):
            critical = Q(kv * size * rate, 2 * d * bw)
            lo = int(critical) - (critical.denominator == 1)
            for b in range(lo, int(critical) + 2):
                block = 2*b*kv*size
                yield dict(p=p, b=b, d=d, dkv=kv, bytes=size, bw=bw, rate=rate,
                           critical=str(critical), comm=str(Q(block, bw)),
                           compute=str(Q(4*b*b*d, rate)), full=p*block, slots=2*block,
                           margin=2*b*d*bw - kv*size*rate)


def f32(x):
    return unpack(">f", pack(">f", x))[0]


def drift():
    # Each token is a shard. Fix a query, start locally, and rotate in both directions.
    for p in (3, 4, 8, 16, 64):
        for kind in ("partition", "cancellation"):
            v = [1, 0] + [0]*(p-2) if kind == "partition" else [1, -1] + [1]*(p-2)
            for r in range(p):
                e = [24, 0 if kind == "partition" else 24] + [-8]*(p-2)
                if r >= 2:
                    e[r] = 0
                w = [Q(2)**k if j <= r else Q(0) for j, k in enumerate(e)]
                exact = sum(x*y for x, y in zip(w, v)) / sum(w)
                bits = []
                for step in (1, -1):
                    s = z = 0.0
                    for t in range(p):
                        j = (r + step*t) % p
                        z = f32(z + float(w[j]))
                        s = f32(s + f32(float(w[j])*v[j]))
                    bits.append([pack(">f", x).hex() for x in (s, z, f32(s/z))])
                yield dict(p=p, r=r, kind=kind, e=e, v=v, exact=str(exact),
                           cw=bits[0], ccw=bits[1])


def materialize(path, payload, write):
    if write:
        path.write_bytes(payload)
    elif path.read_bytes() != payload:
        raise ValueError(f"noncanonical file: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace fixtures and digest list")
    write = parser.parse_args().write
    sources = (attention, drift, overlap, work)
    manifest = []
    expected = set()
    for source in sources:
        name = f"data/{source.__name__}.jsonl"
        expected.add(ROOT / name)
        payload = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                          for r in source()).encode("ascii")
        materialize(ROOT / name, payload, write)
        manifest.append(f"{sha256(payload).hexdigest()}  {name}\n")
    if set((ROOT / "data").glob("*.jsonl")) != expected:
        raise ValueError("unexpected fixture in data/")
    materialize(ROOT / "SHA256SUMS", "".join(manifest).encode("ascii"), write)
    print(f"canonical data files={len(manifest)} write={write}")


if __name__ == "__main__":
    main()
