"""Reconstruct and check the three transcripts without importing the producer."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCHEDULES = (("short", 8), ("uniform", 64), ("late", 32), ("early", 32))
CASES = ("det", "third", "half", "ddpm", "wide", "max")
FIELDS = {
    "bayes": "mu tau2 y score post_mean post_var model_mean model_var kl_linear kl_ratio nll_linear",
    "ddim": "kind sigma2 r2 mean var",
    "schedules": "u c s a beta bar gain var p0 pt pvar x0 eps xt v snr we wv",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_tables(directory):
    files = [key + ".jsonl" for key in FIELDS]
    require({p.name for p in directory.iterdir()} == {*files, "SHA256SUMS"}, "file set")
    require(all(p.is_file() and not p.is_symlink() for p in directory.iterdir()), "file type")
    contents = {name: (directory / name).read_bytes() for name in files}
    expected = "".join(f"{sha256(blob).hexdigest()}  {name}\n"
                       for name, blob in contents.items())
    require((directory / "SHA256SUMS").read_bytes() == expected.encode(), "manifest")
    return {key: iter(contents[key + ".jsonl"].splitlines(keepends=True)) for key in FIELDS}


def record(streams, table, name, step, kind=None):
    raw = next(streams[table], None)
    require(raw is not None, f"missing {table} record")
    row = json.loads(raw)
    keys = set(FIELDS[table].split()) | {"name", "t"}
    require(type(row) is dict and row.keys() == keys, f"{table} schema")
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    require(raw == canonical, f"{table} encoding")
    require(row.pop("name") == name and type(row["t"]) is int and row.pop("t") == step,
            f"{table} schedule order")
    if kind is not None:
        require(row.pop("kind") == kind, "DDIM case order")
    absent = set()
    if table == "bayes":
        absent = {"kl_linear", "kl_ratio"} if step == 1 else {"nll_linear"}
    for key, value in row.items():
        if key in absent:
            require(value is None, f"unexpected {key}")
        else:
            require(type(value) is str, f"{key} type")
            row[key] = Q(value)
            require(str(row[key]) == value, f"noncanonical {key}")
    return row


def check_step(row, name, t, length, prev_c, prev_var, innovations):
    # Invert stereographic projection. The positive quadrant fixes both signs.
    u, c, s = row["u"], row["c"], row["s"]
    d = length + 1
    index = Q(t, d)
    if name == "early":
        index = Q(t * t, d * d)
    if name == "late":
        index = Q(t * (2 * d - t), d * d)
    require(0 < c < prev_c and s > 0 and c*c + s*s == 1, "unit circle")
    require(s / (1 + c) == u == index, "schedule parameter")
    a, beta = row["a"], row["beta"]
    require(0 < beta < 1 and 0 < a < 1 and a*a == 1 - beta, "step")
    require(a * prev_c == c and row["bar"] == c*c, "cumulative attenuation")

    # Unroll the independent innovation variances, newest to oldest.
    innovations.append((a, beta))
    product, variance = Q(1), Q(0)
    for amplitude, noise in reversed(innovations):
        variance += product**2 * noise
        product *= amplitude
    require(row["gain"] == product == c, "forward mean coefficient")
    require(row["var"] == variance == s*s == 1 - row["bar"], "forward variance")

    p0, pt, pv = row["p0"], row["pt"], row["pvar"]
    if t == 1:
        require((p0, pt, pv) == (1, 0, 0), "initial point mass")
    else:
        # Match quadratic and both linear coefficients in the conditional exponent.
        precision = a*a / beta + 1 / prev_var
        require(pv * precision == 1, "posterior precision")
        require(p0 * precision == prev_c / prev_var, "posterior data coefficient")
        require(pt * precision == a / beta, "posterior observation coefficient")
        require(0 < pv < beta and pv < prev_var, "strict variance bound")
    require(p0 * variance == prev_c * beta and pt * variance == a * prev_var
            and pv * variance == prev_var * beta, "closed posterior")

    x, e, y, v = (row[k] for k in ("x0", "eps", "xt", "v"))
    require(7*x == 2*t - 9 and 11*e == (-1)**t * (t + 3), "probe")
    require(c*y - s*v == x and s*y + c*v == e, "inverse rotation")
    require(x*x + e*e == y*y + v*v, "energy")
    require((y - c*x)/s == e and (y - s*e)/c == x, "noise and data inverses")
    require((e - s*y)/c == v == (c*y - x)/s, "velocity inverses")
    require(c*e - s*x == v and c*x + s*e == y, "forward rotation")
    require(p0*x + pt*y == (y - beta*e/s)/a, "noise posterior mean")
    require(row["snr"] == c*c / (s*s) == row["we"] == row["wv"] - 1, "loss ratios")
    # A non-unit signed prediction error at fixed y tests the direction of the ratios.
    dx = Q(-2, 3)
    new_e = (y - c*(x + dx)) / s
    new_v = c*new_e - s*(x + dx)
    require((new_e-e)**2 == row["we"]*dx**2 and (new_v-v)**2 == row["wv"]*dx**2,
            "loss rescaling")


def check_ddim(row, kind, step, prev_c, prev_var):
    z, r2 = row["sigma2"], row["r2"]
    pv, c, variance = step["pvar"], step["c"], step["var"]
    targets = {"det": 0, "third": pv/9, "half": pv/4, "ddpm": pv,
               "wide": 2*prev_var/3, "max": prev_var}
    require(0 <= z <= prev_var and z == targets[kind], "innovation range")
    require(r2 >= 0 and r2 * variance == prev_var - z, "squared slope")

    # Conditional mean (prev_c - R*c)*x0 + R*x_t, R the nonnegative slope.
    # Keep constant and R coefficients separate, including for irrational R.
    x = step["x0"]
    intercept = (prev_c*x, -c*x)
    expected = (intercept[0], intercept[1] + step["gain"]*x)
    require(expected == (row["mean"], 0), "DDIM mean coefficients")
    require(row["var"] == r2*variance + z == prev_var, "DDIM total variance")
    if kind == "det":
        require(r2 == prev_var / variance and z == 0, "deterministic transport")
    if kind == "ddpm":
        pt = step["pt"]
        require(pt >= 0 and pt*pt == r2 and prev_c - pt*c == step["p0"],
                "DDIM to DDPM coefficients")


def check_mixture(c, h, y):
    # Component identities can be multiplied by arbitrary responsibilities.
    # For a concrete mixture, choose equal marginal density at y so the
    # responsibilities are exactly the distinct mixing proportions.
    prior_var = Q(4, 7)
    means = (y/c - 2, y/c + 2)
    weights = (Q(1, 4), Q(3, 4))
    variance = c*c*prior_var + h
    require((y-c*means[0])**2 == (y-c*means[1])**2, "equal likelihood")
    score, posterior = Q(0), Q(0)
    for mu, weight in zip(means, weights, strict=True):
        gradient = (c*mu - y) / variance
        center = (mu/prior_var + c*y/h) / (1/prior_var + c*c/h)
        require(c*center == y + h*gradient, "component Tweedie")
        score += weight*gradient
        posterior += weight*center
    require(posterior == (y + h*score)/c, "mixture Tweedie")


def check_bayes(row, step, t):
    c, h, y = step["c"], step["var"], row["y"]
    mu, tau = row["mu"], row["tau2"]
    require((mu, tau, y) == (Q(3, 7), Q(5, 3), step["xt"]), "prior and observation")
    precision = 1/tau + c*c/h
    require(precision * row["post_var"] == 1, "conjugate variance")
    require(precision * row["post_mean"] == mu/tau + c*y/h, "conjugate mean")
    require((c*c*tau + h)*row["score"] == c*mu - y, "marginal score")
    require(c*row["post_mean"] == y + h*row["score"], "Gaussian Tweedie")
    check_mixture(c, h, y)

    # Integrate the model quadratic against the posterior by raw moments.
    qm = step["p0"]*step["x0"] + step["pt"]*y
    qv = step["pvar"]
    pm, pv = row["model_mean"], row["model_var"]
    require(5*(pm - qm) == step["p0"] and pv == step["beta"], "reverse probe")
    cross = (qv + qm**2 - 2*pm*qm + pm**2) / pv
    if t == 1:
        require(2*row["nll_linear"] == cross, "decoder quadratic")
    else:
        require(2*row["kl_linear"] == cross - 1, "KL quadratic")
        require(row["kl_ratio"]*qv == pv and row["kl_ratio"] > 1, "KL logarithm")


def verify(directory):
    streams = read_tables(directory)
    for name, length in SCHEDULES:
        prev_c, prev_var = Q(1), Q(0)
        innovations = []
        for t in range(1, length + 1):
            try:
                step = record(streams, "schedules", name, t)
                check_step(step, name, t, length, prev_c, prev_var, innovations)
                for kind in CASES:
                    check_ddim(record(streams, "ddim", name, t, kind), kind, step, prev_c, prev_var)
                check_bayes(record(streams, "bayes", name, t), step, t)
                prev_c, prev_var = step["c"], step["var"]
            except (ArithmeticError, ValueError) as exc:
                raise ValueError(f"{name} step {t} - {exc}") from exc
    for key, stream in streams.items():
        require(next(stream, None) is None, f"trailing {key} record")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "data")
    verify(parser.parse_args().directory)
    steps = sum(length for _, length in SCHEDULES)
    print(f"PASS schedules={len(SCHEDULES)} steps={steps} strict_posteriors={steps-len(SCHEDULES)} "
          f"ddim={steps*len(CASES)} bayes={steps} mixtures={steps} residual=0")
