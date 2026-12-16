"""Build deterministic rational fixtures using the closed-form identities."""

import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path


def encode_fraction(value):
    if not isinstance(value, F):
        raise TypeError(f"unexpected value {value!r}")
    return str(value)


def write_rows(path, rows):
    digest = hashlib.sha256()
    with path.open("wb") as out:
        for row in rows:
            line = json.dumps(
                row, default=encode_fraction, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            )
            payload = (line + "\n").encode("utf-8")
            out.write(payload)
            digest.update(payload)
    return f"{digest.hexdigest()}  {path.name}\n"


def steps():
    for name, length in (("short", 8), ("uniform", 64), ("late", 32), ("early", 32)):
        prev_c, prev_s = F(1), F(0)
        gain, variance = F(1), F(0)
        for t in range(1, length + 1):
            u = F(t, length + 1)
            if name == "late":
                u = 1 - (1 - u) ** 2
            elif name == "early":
                u = u ** 2
            c = (1 - u * u) / (1 + u * u)
            s = 2 * u / (1 + u * u)
            a = c / prev_c
            beta = 1 - a * a
            gain = a * gain
            variance = a * a * variance + beta

            x0, eps = F(2 * t - 9, 7), F((-1) ** t * (t + 3), 11)
            xt, v = c * x0 + s * eps, c * eps - s * x0
            # Hold xt fixed and perturb the clean prediction by one unit.
            eps_hat = (xt - c * (x0 + 1)) / s
            v_hat = c * eps_hat - s * (x0 + 1)
            yield {
                "name": name, "t": t, "u": u, "c": c, "s": s, "a": a,
                "beta": beta, "bar": c * c, "gain": gain, "var": variance,
                "p0": prev_c * beta / (s * s),
                "pt": a * prev_s ** 2 / (s * s),
                "pvar": beta * prev_s ** 2 / (s * s),
                "x0": x0, "eps": eps, "xt": xt, "v": v,
                "snr": (c / s) ** 2, "we": (eps_hat - eps) ** 2,
                "wv": (v_hat - v) ** 2,
            }, prev_c, prev_s
            prev_c, prev_s = c, s


def ddim_rows(step, prev_c, prev_s):
    # The coefficient of the formal root of r2 must vanish in the mean.
    if (step["gain"] - step["c"]) * step["x0"] != 0:
        raise ArithmeticError("uncentered forward residual")
    pvar, budget = step["pvar"], prev_s ** 2
    for kind, sigma2 in (
        ("det", F(0)), ("third", pvar / 9), ("half", pvar / 4),
        ("ddpm", pvar), ("wide", 2 * budget / 3), ("max", budget),
    ):
        r2 = (budget - sigma2) / step["s"] ** 2
        yield {
            "name": step["name"], "t": step["t"], "kind": kind,
            "sigma2": sigma2, "r2": r2, "mean": prev_c * step["x0"],
            "var": r2 * step["var"] + sigma2,
        }


def bayes_row(step):
    mu, tau2 = F(3, 7), F(5, 3)
    y, c, s = step["xt"], step["c"], step["s"]
    marginal_var = c * c * tau2 + s * s
    score = (c * mu - y) / marginal_var

    # The reverse model uses a perturbed clean prediction and step variance.
    model_mean = step["p0"] * (step["x0"] + F(1, 5)) + step["pt"] * y
    model_var = step["beta"]
    kl_linear = kl_ratio = nll_linear = None
    if step["t"] == 1:
        nll_linear = (step["x0"] - model_mean) ** 2 / (2 * model_var)
    else:
        posterior_mean = step["p0"] * step["x0"] + step["pt"] * y
        expected_error = step["pvar"] + (posterior_mean - model_mean) ** 2
        kl_linear = expected_error / (2 * model_var) - F(1, 2)
        kl_ratio = model_var / step["pvar"]
    return {
        "name": step["name"], "t": step["t"], "mu": mu, "tau2": tau2, "y": y,
        "score": score, "post_mean": (y + s * s * score) / c,
        "post_var": tau2 - (c * tau2) ** 2 / marginal_var,
        "model_mean": model_mean, "model_var": model_var,
        "kl_linear": kl_linear, "kl_ratio": kl_ratio, "nll_linear": nll_linear,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    dest = parser.parse_args().outdir
    dest.mkdir(parents=True, exist_ok=True)

    records = list(steps())
    bayes = (bayes_row(step) for step, _, _ in records)
    ddim = (row for args in records for row in ddim_rows(*args))
    schedules = (step for step, _, _ in records)
    manifest = (
        write_rows(dest / "bayes.jsonl", bayes)
        + write_rows(dest / "ddim.jsonl", ddim)
        + write_rows(dest / "schedules.jsonl", schedules)
    )
    (dest / "SHA256SUMS").write_bytes(manifest.encode("ascii"))


if __name__ == "__main__":
    main()
