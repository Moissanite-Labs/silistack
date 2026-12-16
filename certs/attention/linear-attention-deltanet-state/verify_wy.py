"""Verify submitted WY factors, affine maps and traces against direct updates."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path


# Demand complete coverage even if a line or a whole partition goes missing.
CASES = {"ungated": (32, 4, 3), "gated": (35, 3, 2), "signed": (17, 2, 4),
         "repeated": (19, 5, 2), "scalar": (16, 1, 1)}
WIDTHS = (1, 2, 4, 8, 16)


class Invalid(ValueError):
    """A certificate failed a named check."""


def require(condition, check):
    if not condition:
        raise Invalid(check)


def tensor(node, *shape):
    if shape:
        require(type(node) is list and len(node) == shape[0], "shape")
        return [tensor(item, *shape[1:]) for item in node]
    require(type(node) is str, "rational")
    try:
        x = Q(node)
    except (ValueError, ZeroDivisionError) as exc:
        raise Invalid("rational") from exc
    require(str(x) == node, "rational")
    return x


def sequential(state, tokens):
    """Direct error-correction update. Read out after the write."""
    states, outputs = [], []
    for k, v, q, beta, alpha in tokens:
        new, out = [], []
        for a, row in enumerate(state):
            prediction = sum(row[h] * k[h] for h in range(len(row)))
            error = beta * (v[a] - alpha * prediction)
            updated = [alpha * s + error * k[h] for h, s in enumerate(row)]
            new.append(updated)
            out.append(sum(updated[h] * q[h] for h in range(len(q))))
        state = new
        states.append(new)
        outputs.append(out)
    return states, outputs


def verify_factors(block, tokens, dk, dv):
    n = len(tokens)
    t = tensor(block["T"], n, n)
    u = tensor(block["U"], n, dv)
    w = tensor(block["W"], n, dk)
    prefix = []
    decay = Q(1)
    for i, (key, _, _, rate, gate) in enumerate(tokens):
        decay *= gate
        prefix.append(decay)
        # Test the defining equation in every column, even above the diagonal.
        lower = [rate * decay / prefix[j] *
                 sum(key[h] * tokens[j][0][h] for h in range(dk)) for j in range(i)]
        for col in range(n):
            entry = t[i][col] + sum(lower[j] * t[j][col] for j in range(i))
            require(entry == (rate if i == col else 0), "triangular residual")
        for a in range(dv):
            require(u[i][a] == sum(t[i][j] * tokens[j][1][a] for j in range(n)), "U")
        for h in range(dk):
            require(w[i][h] == sum(t[i][j] * prefix[j] * tokens[j][0][h]
                                   for j in range(i + 1)), "W")
    return u, w, prefix


def verify_transfer(tokens, dk, dv, u, w, prefix):
    """Test the whole affine map S -> S A + B, with [A; B] stacked vertically."""
    rows = dk + dv
    stacked = [[int(a == h) for h in range(dk)] for a in range(rows)]
    for i, (key, value, _, beta, alpha) in enumerate(tokens):
        transition = [[alpha * (int(h == b) - beta * key[h] * key[b])
                       for b in range(dk)] for h in range(dk)]
        scaled_keys = [[prefix[i] * x / prefix[j] for x in tokens[j][0]]
                       for j in range(i + 1)]
        for a in range(rows):
            row = stacked[a]
            new = [sum(row[h] * transition[h][b] for h in range(dk))
                   for b in range(dk)]
            if a >= dk:
                for b in range(dk):
                    new[b] += beta * value[a - dk] * key[b]
            stacked[a] = new

            # A = gamma I - W^t diag(Gamma_i) K, B = U^t diag(Gamma_i) K.
            coefficients = [-w[j][a] if a < dk else u[j][a - dk] for j in range(i + 1)]
            for b in range(dk):
                entry = prefix[i] * int(a == b)
                entry += sum(c * scaled_keys[j][b] for j, c in enumerate(coefficients))
                require(entry == new[b], "affine map")


def decode(record):
    require(set(record) == {"name", "initial", "tokens", "partitions"}, "schema")
    count, dk, dv = CASES[record["name"]]
    initial = tensor(record["initial"], dv, dk)
    require(len(record["tokens"]) == count, "length")
    tokens = []
    for item in record["tokens"]:
        require(type(item) is list and len(item) == 5, "token")
        key, value, query, rate, gate = item
        gate = tensor(gate)
        require(gate > 0, "positive gate")
        tokens.append((tensor(key, dk), tensor(value, dv), tensor(query, dk),
                       tensor(rate), gate))
    # Keep the advertised cases non-vacuous even after regenerating the files.
    require(any(any(row) for row in initial), "empty initial")
    gates = {t[4] for t in tokens}
    family = record["name"]
    if family == "ungated":
        require(gates == {1}, "ungated")
    elif family == "gated":
        require(len(gates) >= 3 and min(gates) < max(gates) <= 1, "gated")
    elif family == "signed":
        rates = {t[3] for t in tokens}
        require(min(rates) < 0 < max(rates) and max(gates) > 1
                and any(not any(t[0]) for t in tokens), "signed")
    elif family == "repeated":
        axis = tokens[0][0]
        require(any(axis) and all(t[0] == [(-1)**i * x for x in axis]
                                  for i, t in enumerate(tokens)), "repeated")
    return initial, tokens


def encode(obj):
    return json.dumps(obj, default=str, separators=(",", ":"), sort_keys=True).encode("ascii")


def verify(record):
    initial, tokens = decode(record)
    dk, dv = len(initial[0]), len(initial)
    states, outputs = sequential(initial, tokens)
    reference = encode([states, outputs])
    partitions = record["partitions"]
    require(set(partitions) == set(map(str, WIDTHS)), "partitions")
    stats = Counter(tokens=len(tokens), sequences=1)
    for width in WIDTHS:
        blocks = partitions[str(width)]
        offsets = range(0, len(tokens), width)
        require(type(blocks) is list and len(blocks) == len(offsets), "block count")
        trace, reads = [], []
        for start, block in zip(offsets, blocks, strict=True):
            require(set(block) == {"T", "U", "W", "states", "outputs"}, "fields")
            chunk = tokens[start:start + width]
            n = len(chunk)
            factors = verify_factors(block, chunk, dk, dv)
            verify_transfer(chunk, dk, dv, *factors)
            s = tensor(block["states"], n, dv, dk)
            o = tensor(block["outputs"], n, dv)
            require(s == states[start:start + n], "state")
            require(o == outputs[start:start + n], "output")
            trace.extend(block["states"])
            reads.extend(block["outputs"])
            stats.update(blocks=1, triangular=n*n, affine=n*(dk+dv)*dk,
                         states=n*dv*dk, outputs=n*dv)
        require(encode([trace, reads]) == reference, "byte identity")
    return stats


def expect_invalid(check, function, *args):
    try:
        function(*args)
    except Invalid as exc:
        require(str(exc) == check, f"expected {check}, got {exc}")
    else:
        raise Invalid(f"missed mutation for {check}")


def negative_controls(records):
    by_name = {r["name"]: r for r in records}
    source = by_name["scalar"]
    dense = by_name["gated"]
    # Bypass file integrity checks. Each alteration must reach the intended check.
    cases = [
        (["initial", 0], [], "shape"),
        (["initial", 0, 0], "1/0", "rational"),
        (["initial", 0, 0], "2/2", "rational"),
        (["tokens", 0, 4], "0", "positive gate"),
        (["tokens", 2, 4], "-1", "positive gate"),
        (["tokens", 0, 3], "0", "triangular residual"),
        (["tokens", 0, 4], "5", "W"),
        (["tokens", 0, 0, 0], "71", "W"),
        (["tokens", 0, 1, 0], "71", "U"),
        (["tokens", 0, 2, 0], "71", "output"),
        (["initial", 0, 0], "71", "state"),
        (["partitions", "1"], [], "block count"),
        (["partitions", "1", 0], {}, "fields"),
        (["partitions"], {}, "partitions"),
        (["tokens"], [], "length"),
        (["tokens", 0], [], "token"),
    ]
    for width in WIDTHS:
        root = ["partitions", str(width), -1]
        for field, index, check in (
                ("T", [-1, 0], "triangular residual"), ("U", [-1, 0], "U"),
                ("W", [-1, 0], "W"), ("states", [-1, 0, 0], "state"),
                ("outputs", [-1, 0], "output")):
            cases.append((root + [field] + index, "73", check))
        if width > 1:
            cases.append((root + ["T", 0, -1], "1", "triangular residual"))
    for path, replacement, check in cases:
        # The scalar first write erases its entire input. Use a dense key here.
        changed = deepcopy(dense if check == "state" and path[0] == "initial" else source)
        parent = changed
        for sub in path[:-1]:
            parent = parent[sub]
        parent[path[-1]] = replacement
        expect_invalid(check, verify, changed)
    count = len(cases)
    for name in ("ungated", "gated", "signed", "repeated"):
        changed = deepcopy(by_name[name])
        if name == "repeated":
            changed["tokens"][1][0][0] = "5"
        else:
            for item in changed["tokens"]:
                item[4] = "1/2" if name == "ungated" else "1"
        expect_invalid(name, verify, changed)
        count += 1

    # Inject faults after factor validation, so the map check itself must fire.
    state, tokens = decode(dense)
    dk, dv = len(state[0]), len(state)
    chunk = tokens[:16]
    factors = verify_factors(dense["partitions"]["16"][0], chunk, dk, dv)
    for part in (0, 1):
        changed = deepcopy(factors)
        changed[part][-1][0] += 1
        expect_invalid("affine map", verify_transfer, chunk, dk, dv, *changed)
        count += 1
    return count


def main():
    lines = Path(__file__).with_name("data").joinpath("wy.jsonl").read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in lines]
    require([x["name"] for x in records] == list(CASES), "inventory")
    counts = Counter()
    for line, record in zip(lines, records, strict=True):
        require(encode(record) + b"\n" == line, "canonical JSON")
        counts.update(verify(record))
    mutations = negative_controls(records)
    print("WY", *(f"{k}={v}" for k, v in counts.items()),
          f"widths=1,2,4,8,16 residual=0 differing_bytes=0 mutations_rejected={mutations}")


if __name__ == "__main__":
    main()
