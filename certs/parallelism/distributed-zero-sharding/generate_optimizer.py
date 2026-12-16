"""Dense certificates from weighted sums of prescribed mean gradients."""

from fractions import Fraction as Q


def _example(name, ranks, size):
    decay = Q(2, 3)
    start = [Q(i - 3, i + 4) for i in range(size)]
    weights = start
    history = [[] for _ in start]
    displacements = [Q(0) for _ in start]
    roots = [Q((i + 1) % 5, i + 2) for i in range(size)]
    steps = []

    for t in range(1, 6):
        state = []
        targets = [[] for _ in range(ranks)]
        for i, previous in enumerate(weights):
            if name == "adam":
                # With S = sum_{j=0}^{t-1} 2^(-j), choose g and h' on
                # (S-1) h^2 + g^2 = S (h')^2. Then h' = sqrt(v_hat).
                g = roots[i]
                if t > 1:
                    s = 2 - Q(1, 2 ** (t - 1))
                    g *= (3 * s - 4) / (4 - s)
                    roots[i] *= s / (4 - s)
                g *= (-1) ** (i + t)
            else:
                g = Q((t * (i + 3) + 2 * i) % 13 - 6, i + t + 1)

            # Each local loss is (weight - target)^2 / 2. Rank offsets sum to zero.
            for r, local in enumerate(targets):
                offset = Q((2 * r + 1 - ranks) * (i + t), 3 * t + 1)
                local.append(str(previous - g - offset))

            history[i].append(g)
            weighted = sum(decay**j * x for j, x in enumerate(reversed(history[i])))
            if name == "adam":
                first = (1 - decay) * weighted
                second = (1 - Q(1, 2**t)) * roots[i] ** 2
                direction = first / (1 - decay**t) / (roots[i] + Q(1, 19))
                moments = [first, second]
            else:
                direction = weighted
                moments = [weighted]
            displacements[i] += direction
            state.append([start[i] - displacements[i] / 7, *moments])

        weights = [entry[0] for entry in state]
        steps.append({"targets": targets, "after": [list(map(str, x)) for x in state]})

    return {"algorithm": name, "ranks": ranks, "initial": list(map(str, start)), "steps": steps}


def rows():
    for name in ("adam", "momentum"):
        for ranks in (1, 2, 3, 4, 5, 8):
            for size in (1, 2 * ranks, 2 * ranks + 1):
                yield _example(name, ranks, size)
