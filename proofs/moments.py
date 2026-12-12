"""Conditional moments of a two-step return as polynomials in lambda."""

from fractions import Fraction as Q

from proofs.advantage import gae, td

MOMENTS = "Bias and variance along a two-step trace"
BOOTSTRAP = "Bias from a misspecified terminal bootstrap"


def generate():
    # Conditional on the initial state and action. Only the second reward varies.
    gamma = Q(3, 4)
    rewards = [-1, 3]
    masses = [Q(1, 4), Q(3, 4)]
    critic = [1, 3, 0]
    first = Q(1, 2)
    outcomes = [td([first, r], critic, gamma) for r in rewards]
    lines = [[d[0], gamma * d[1]] for d in outcomes]
    target = first - critic[0] + gamma * sum(p * r for p, r in zip(masses, rewards))
    mean = [sum(p * line[j] for p, line in zip(masses, lines)) for j in range(2)]
    bias = [mean[0] - target, mean[1]]
    variance = [0, 0, 0]
    for p, (a, b) in zip(masses, lines):
        x, y = a - mean[0], b - mean[1]
        variance[0] += p * x * x
        variance[1] += 2 * p * x * y
        variance[2] += p * y * y
    u, v = bias
    mse = [variance[0] + u * u, variance[1] + 2 * u * v, variance[2] + v * v]
    optimum = -mse[1] / (2 * mse[2])
    moments = {
        "gamma": gamma, "first_reward": first, "second_rewards": rewards,
        "probabilities": masses, "critic": critic, "target": target,
        "advantages": lines, "bias": bias, "variance": variance,
        "mean_squared_error": mse, "minimising_lambda": optimum,
    }

    # Compare otherwise identical truncated trajectories at lambda = 1.
    true_tail, estimate = Q(4, 3), Q(8, 3)
    returns = [
        [gae(td([first, r], [critic[0], critic[1], tail], gamma), gamma, 1)[0]
         for r in rewards]
        for tail in [true_tail, estimate]
    ]
    truncated = {
        "continuation": true_tail, "prediction": estimate,
        "true_advantages": returns[0], "estimated_advantages": returns[1],
        "bias": sum(p * (b - a) for p, a, b in zip(masses, *returns)),
    }
    return [
        {"name": MOMENTS, "kind": "theorem", "witness": moments},
        {"name": BOOTSTRAP, "kind": "counterexample", "witness": truncated},
    ]


def verify(records):
    if [(r["name"], r["kind"]) for r in records] != [
        (MOMENTS, "theorem"), (BOOTSTRAP, "counterexample")
    ]:
        raise ValueError("missing moment certificate")
    w, tail = [r["witness"] for r in records]
    p = w["probabilities"]
    if len(p) != 2 or min(p) <= 0 or sum(p) != 1:
        raise ValueError("invalid conditional law")
    g = w["gamma"]
    v0, v1, end = w["critic"]
    if not 0 < g <= 1 or end != 0 or len(w["second_rewards"]) != 2:
        raise ValueError("invalid horizon")
    base = w["first_reward"] - v0
    full = [base + g * r for r in w["second_rewards"]]
    target = p[0] * full[0] + p[1] * full[1]
    if w["target"] != target:
        raise ValueError("incorrect expected return")
    # Linear interpolation between the one-step TD and the realised return.
    start = base + g * v1
    if w["advantages"] != [[start, x - start] for x in full]:
        raise ValueError("incorrect advantage line")
    # For a binary law Var(X) = p(1-p)(x0-x1)^2. The two lines
    # coincide at zero, so the variance scales exactly as lambda^2.
    b = start - target
    v = p[0] * p[1] * (full[0] - full[1]) ** 2
    if b == 0 or v == 0 or w["bias"] != [b, -b] or w["variance"] != [0, 0, v]:
        raise ValueError("incorrect bias or variance")
    a, d, e = w["mean_squared_error"]
    z = w["minimising_lambda"]
    if [a, d, e] != [b*b, -2*b*b, b*b + v] or e <= 0 or 2*e*z + d or not 0 < z < 1:
        raise ValueError("incorrect risk or minimum")
    for key, field in (("true_advantages", "continuation"),
                       ("estimated_advantages", "prediction")):
        if tail[key] != [x + g**2 * tail[field] for x in full]:
            raise ValueError("incorrect bootstrapped advantage")
    gap = g**2 * (tail["prediction"] - tail["continuation"])
    if gap == 0 or tail["bias"] != gap:
        raise ValueError("terminal error failed to survive telescoping")
