"""Exercise the public API against certified data, including both zero signs."""

import json
import runpy
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        sys.exit(f"FAIL {message}")


def rejects(exception, function, *args):
    try:
        function(*args)
    except exception:
        return
    sys.exit(f"FAIL invalid input accepted in {function.__name__}")


def rows(name):
    with (ROOT / "data" / (name + ".jsonl")).open(encoding="ascii") as stream:
        yield from map(json.loads, stream)


def check(lib):
    formats = {name: lib[name] for name in ("E4M3FN", "E5M2")}
    for name, fmt in formats.items():
        target = formats["E5M2" if name == "E4M3FN" else "E4M3FN"]
        enc = lib["encode_" + name.lower()]
        dec = lib["decode_" + name.lower()]
        casts = Counter()
        for row in rows(name.lower()):
            i = row["code"]
            x = dec(i)
            q = None if row["value"] is None else Fraction(row["value"])
            require((x.code, x.value, x.kind, x.m, x.e) == (i, q, row["kind"], row["m"], row["e"]),
                    f"round decode {name} {i}")
            if q is not None:
                require(type(x.value) is Fraction and enc(x) == enc(x, False) == i,
                        f"round {name} {i}")
                require(dec(i ^ 128).value == -q, f"round negation {name} {i}")
                cast = target.decode(row["cast_nonsat"])
                casts["exact" if cast.value == q else cast.kind] += 1
        want_casts = ({"exact": 136, "normal": 118} if name == "E4M3FN" else
                      {"exact": 136, "+0": 20, "-0": 20, "subnormal": 16, "NaN": 56})
        require(casts == want_casts, f"cast distribution {name}")
        require(all(dec(i).value < dec(i + 1).value for i in range(fmt.last)),
                f"round monotonicity {name}")
        for row in rows("midpoints"):
            if row["format"] != name:
                continue
            if row["lower"] < fmt.last:
                lo = row["lower"]
                left, right = dec(lo).value, dec(lo + 1).value
                require(enc((2 * left + right) / 3) == lo and
                        enc((left + 2 * right) / 3) == lo + 1,
                        f"tie rational neighbors {name} {lo}")
            reason = "overflow" if row["lower"] == fmt.last else "tie"
            mid = Fraction(row["mid"])
            for sat, key in ((True, "sat"), (False, "nonsat")):
                for d, code in zip((-1, 0, 1), row[key], strict=True):
                    q = mid + Fraction(d, 1 << 30)
                    require(enc(q, sat) == code and enc(-q, sat) == (128 | code),
                            f"{reason} {name} {row['lower']} {d} {key}")
        for row in rows(name.lower()):
            i = row["code"]
            x = dec(i)
            require(target.encode(x) == row["cast_sat"] and
                    target.encode(x, False) == row["cast_nonsat"], f"cast {name} {i}")
        require(fmt.dot([1], [1]) == dec(1).value**2, f"dot {name}")
        require(fmt.dot([], []) == 0, "dot empty")
        above = fmt.points[-1] * Fraction(3, 2)
        require(fmt.quantize_blocks([above], 1)[0][0] == 2, f"scale ceiling {name}")
        for row in rows("scaling"):
            if row["format"] != name:
                continue
            block, = fmt.quantize_blocks(map(Fraction, row["values"]), row["size"])
            want = Fraction(row["scale"]), row["codes"], list(map(Fraction, row["restored"]))
            require(block == want, f"scale {name} size={row['size']} offset={row['offset']}")
        rejects(ValueError, fmt.dot, [1], [])
        rejects(ValueError, fmt.dot, [127], [1])
        rejects(ValueError, fmt.quantize_blocks, [1], 0)
        rejects(ValueError, dec, -1)
        rejects(ValueError, dec, 256)
        rejects(TypeError, enc, "1")
        rejects(TypeError, enc, True)
        rejects(TypeError, enc, 0, 1)
        require(enc(10**500, False) == fmt.last + 1 and
                enc(-Fraction(1, 10**500)) == 128, "extreme rational")

    a = formats["E4M3FN"]
    require(a.encode(Fraction(4863, 4096)) == 0x39 and a.encode(Fraction(19, 16)) == 0x3A,
            "double rounding")
    require([a.encode(n, False) for n in (463, 464, 465)] == [126, 126, 127],
            "overflow E4M3FN")
    require(a.dot([0x20] * 256, [0x38] * 256) == 32, "dot eighths")
    require(a.dot([126, 1, 254], [126, 1, 126]) == Fraction(1, 1 << 18),
            "dot cancellation")
    finite = {n: {i for i in range(256) if f.decode(i).value is not None}
              for n, f in formats.items()}
    for row in rows("products"):
        left, right = row["left"], row["right"]
        xs, ys = [], []
        for i in finite[left]:
            j = (i + row["shift"]) % 256
            if j in finite[right]:
                xs.append(i)
                ys.append(j)
        q = formats[left].dot(xs, ys, formats[right])
        require(len(xs) == row["finite"] and q == Fraction(row["finite_dot"]),
                f"dot {left} {right} shift={row['shift']}")
    print("API PASS  finite=502 inversions=0 casts=1024 exact_overlap=136 dots=1024")


if __name__ == "__main__":
    require(len(sys.argv) <= 2, "usage: api.py [implementation]")
    check(runpy.run_path(sys.argv[1] if len(sys.argv) == 2 else str(ROOT / "fp8.py")))
