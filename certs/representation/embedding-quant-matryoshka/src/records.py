"""Read and independently recompute the exact claims in a certificate stream."""

from fractions import Fraction
from pathlib import Path
import sys

if __package__:
    from . import certificates as c
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import certificates as c

ROOT = Path(__file__).resolve().parents[1]
MAX_LINE = 10_000
D = 256


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _decode(row: bytes) -> tuple[str, list[int]]:
    _require(0 < len(row) <= MAX_LINE and row.endswith(b'\n'), "invalid line size or ending")
    tag, *fields = row[:-1].split(b' ')
    _require(tag in (b'E', b'P', b'H', b'A', b'B', b'T'), "unknown tag")
    _require(2 <= len(fields) <= 775, "invalid field count")
    _require(all(1 <= len(f) <= 11 for f in fields), "invalid token size")
    values = list(map(int, fields))
    _require(all(abs(v) <= 1_024_000_000 and str(v).encode() == field
                 for field, v in zip(fields, values)), "invalid decimal integer")
    return tag.decode(), values


def _vector(values: list[int], scale: int) -> tuple[Fraction, ...]:
    _require(all(-1000 <= v <= 1000 for v in values), "coordinate out of range")
    return tuple(Fraction(v, scale) for v in values)


def _check_rational(tag: str, v: list[int]) -> None:
    scale = v[0]
    _require(1 <= scale <= 1000, "invalid denominator")
    if tag == 'E':
        _require(len(v) == 1 + D + 5, "invalid energy length")
        energies = c.energy_ladder(_vector(v[1:-5], scale))
        _require(all(a <= b for a, b in zip(energies, energies[1:])), "energy decreased")
        _require(energies == tuple(Fraction(t, scale**2) for t in v[-5:]), "incorrect energy")
        return

    d = v[1]
    if tag == 'P':
        _require(d in c.LADDER and len(v) == 2 + 3 * D + 5, "invalid margin layout")
        q, x, y = (_vector(v[i:i + D], scale) for i in (2, 2 + D, 2 + 2 * D))
        terms = tuple(Fraction(t, scale**2) for t in v[-5:-1])
        delta, qt, dt, full = terms
        _require((full - delta)**2 <= qt * dt, "forged Cauchy-Schwarz bound")
        _require(c.pair_terms(q, x, y, d) == terms, "incorrect gap or tail energy")
        _require(v[-1] == int(c.sufficient(delta, qt, dt)), "incorrect decision")
        return

    _require(d in (4, 16, 64, 256) and len(v) == 2 + 2 * d + 5, "invalid rotation layout")
    x, y = _vector(v[2:2 + d], scale), _vector(v[2 + d:-5], scale)
    hx, hy = c.hadamard(x), c.hadamard(y)
    raw = (c.sign_bits(x) ^ c.sign_bits(y)).bit_count()
    rotated = (c.sign_bits(hx) ^ c.sign_bits(hy)).bit_count()
    dot, ex, ey = c.dot(x, y), c.energy(x), c.energy(y)
    _require(ex > 0 and ey > 0 and dot == 0 and raw == 0 < rotated, "invalid collision")
    _require((c.dot(hx, hy), c.energy(hx), c.energy(hy)) == (dot, ex, ey), "invalid isometry")
    _require(v[-5:] == [raw, rotated, dot * scale**2, ex * scale**2, ey * scale**2],
             "incorrect rotation claims")


def check_line(row: bytes) -> str:
    tag, v = _decode(row)
    if tag in ('E', 'P', 'H'):
        _check_rational(tag, v)
        return tag

    d = v[0]
    _require(1 <= d <= D and len(v) == 1 + 2 * d + (5 if tag == 'T' else 2),
             "invalid quantized layout")
    x, y = v[1:1 + d], v[1 + d:1 + 2 * d]
    direct = c.dot(x, y)
    if tag == 'B':
        h = sum(a != b for a, b in zip(x, y))
        _require(c.binary_dot(x, y) == direct and v[-2:] == [h, direct], "invalid binary claim")
    elif tag == 'T':
        _require(c.ternary_dot(x, y) == direct and v[-5:] == [*c.intersections(x, y), direct],
                 "invalid ternary claim")
    else:
        score, bound = c.asymmetric(x, y)
        _require(abs(score) <= bound and score == direct and v[-2:] == [score, bound],
                 "invalid asymmetric claim")
    return tag


def check_file(path: Path) -> int:
    count = 0
    with open(path, 'rb') as stream:
        while row := stream.readline(MAX_LINE + 1):
            count += 1
            try:
                check_line(row)
            except ValueError as exc:
                raise ValueError(f"line {count}: {exc}") from exc
    _require(count > 0, "empty certificate file")
    return count


if __name__ == '__main__':
    if len(sys.argv) > 2:
        sys.exit("usage: records.py [FILE]")
    try:
        print(check_file(Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / 'data/certificates.txt'))
    except (ValueError, OSError) as error:
        sys.exit(str(error))
