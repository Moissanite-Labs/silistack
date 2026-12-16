"""Compare dispatched native lanes to the rational oracle and the two data files."""

from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rotation(u, v, x, y):
    # Evaluate (u + iv)/(u - iv) via the half-angle parameter.
    if u == 0:
        require(v != 0, "zero pair")
        return -x, -y
    t = F(v, u)
    cosine, sine = (1-t*t)/(1+t*t), 2*t/(1+t*t)
    return cosine*x - sine*y, sine*x + cosine*y


def blend(theta, tau, s):
    cycles = 4096 * theta / tau
    weight = max(0, min(1, (cycles - 1)/31))
    return theta*weight + theta*(1-weight)/s


def check_grid(taus):
    # The thresholds in x are 8*tau and 256*tau. Consecutive integer
    # bounds prove band equality for every integer x, even between samples.
    for tau in taus:
        require(50 < 8*tau < 51 and 1608 < 256*tau < 1609, "band boundaries")


def check_lane(index, fields, taus, rows, aliases):
    (x, s, m, n, u, v, a, b, qx, qy, kx, ky, band, num, den, mp, np,
     rx, ry, rd, sx, sy, sd, dot, dd, c, d) = fields
    theta = F(x, 32768)
    require(1 <= x <= 32768 and 2 <= s <= 64, "frequency domain")
    require(band == (x >= 51) + (x >= 1609), "band")
    require(den == 32768*s*31*5680 and F(num, den) == blend(theta, F(710, 113), s),
            "scaled rate")
    require((mp, np) == (m*num, n*num), "positions")
    rates = []
    for tau in taus:
        rate = (c + d/tau) / (32768*248*s)
        require(rate == blend(theta, tau, s), "symbolic projection")
        rates.append(rate)
    require((rd, sd, dd) == (u*u + v*v, a*a + b*b, rd*sd), "denominators")
    require((F(rx, rd), F(ry, rd)) == rotation(u, v, qx, qy), "query")
    require((F(sx, sd), F(sy, sd)) == rotation(a, b, kx, ky), "key")
    # Compose R(a,b)^T R(u,v) before applying it, without using either output.
    px, py = rotation(a*u+b*v, a*v-b*u, qx, qy)
    require(F(dot, dd) == px*kx + py*ky, "relative dot")

    if index < len(rows):
        row = rows[index]
        require((theta, s, m, n) == (F(row["theta"]), 32, 131072, 131073), "dyadic lane")
        require(("low", "ramp", "high")[band] == row["band"], "certificate band")
        require(rates[:2] == list(map(F, row["enclosure"])) and rates[2] == F(row["rate"]),
                "certificate projection")
        if band == 0:
            angles = aliases[index]["angles"]
            require([F(mp, den), F(np, den)] == list(map(F, angles[1:3])) and np > mp,
                    "exact positions of aliased angles")


def main(executable):
    geometry = json.loads((ROOT / "data/geometry.json").read_bytes())
    bounds = json.loads((ROOT / "data/bounds.json").read_bytes())
    lo, hi = map(F, geometry["pi"])
    taus = (2*hi, 2*lo, hi+lo, F(710, 113), F(333, 53))
    check_grid(taus)
    aliases = {row["pair"]: row for row in bounds["aliases"]}
    rows = geometry["tables"][0]["pairs"]
    lines = subprocess.check_output([executable, "--dump"]).splitlines()
    require(len(lines) == 256, "dump length")
    for index, line in enumerate(lines):
        check_lane(index, map(int, line.split()), taus, rows, aliases)
    print("native/oracle OK 256 lanes, 5 projections, 16 dyadic pairs, 6 aliases")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/verify")
