"""Check tree, pruning and stopping certificates without importing the producer."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

# Power, alphabet size, horizon, leaf count, joint winners by increasing width.
CASES = {
    "greedy": (0, 2, 2, 4, ("00", "10", "10")),
    "binary": (0, 2, 3, 8, ("000", "000", "100")),
    "ternary": (0, 3, 2, 9, ("00", "00", "20")),
    "fixed_drop": (1, 2, 4, 16, ("0000", "1000", "0000")),
    "mixed_drop": (3, 4, 3, 9, ("0", "100", "0")),
    "reversal": (1, 2, 3, 2, ("00", "00", "00")),
    "unsafe": (1, 2, 2, 2, ("0", "10", "10")),
    "dyadic": (1, 2, 4, 4, ("0", "0", "0")),
}


def require(test, detail):
    if not test:
        raise ValueError(detail)


def check_tree(row, case):
    alpha, vocab, limit, size, expected = CASES[case]
    keys = {"case", "alpha", "nodes", "runs", "map", "optimum", "stopping"}
    if case == "dyadic":
        keys.add("log2")
    require(type(row) is dict and set(row) == keys and row["case"] == case, "record identity")
    require(type(row["alpha"]) is int and row["alpha"] == alpha, "exponent")
    nodes = row["nodes"]
    require(type(nodes) is dict, "nodes object")
    children = {"": set()}
    mass = {"": Q(1)}
    for u in sorted(nodes, key=len):
        parent = u[:-1]
        require(0 < len(u) <= limit and u[-1] in "0123"[:vocab], "token or length")
        require(parent in mass, "missing parent")
        children[parent].add(u)
        children[u] = set()
        require(type(nodes[u]) is list and len(nodes[u]) == 2, "edge/path pair")
        edge, path = nodes[u]
        require(type(edge) is str and type(path) is str, "fraction syntax")
        factor = Q(edge)
        require(str(factor) == edge and 0 < factor <= 1, "edge probability")
        mass[u] = mass[parent] * factor
        require(str(mass[u]) == path, "prefix product")
    leaves = {u for u in mass if not children[u]}
    require(len(leaves) == size and max(map(len, leaves)) == limit, "tree shape")
    for u in mass.keys() - leaves:
        require(sum(mass[v] for v in children[u]) == mass[u], "conditional total")
    if case == "dyadic":
        log = row["log2"]
        require(type(log) is dict and log.keys() == mass.keys() and log[""] == 0, "log domain")
        for u in mass:
            require(type(log[u]) is int and -limit <= log[u] <= 0, "integer log")
            if u:
                require(Q(2) ** (log[u] - log[u[:-1]]) == Q(nodes[u][0]), "log step")
            require(Q(2) ** log[u] == mass[u], "log sum")

    def score(x, y, bound=None):
        # Score(x) versus score(y), optionally giving y the maximum final length.
        # Clear denominators with reduced integer exponents and cross products.
        ratio = Q(5 + (bound or len(y)), 5 + len(x)) ** alpha
        m, n = ratio.numerator, ratio.denominator
        a, b = mass[x], mass[y]
        left = a.numerator**m * b.denominator**n
        right = a.denominator**m * b.numerator**n
        return (left > right) - (left < right)

    def ahead(x, y, normal):
        if normal:
            order = score(x, y)
        else:
            order = mass[x] - mass[y]
        return order > 0 or (order == 0 and x < y)

    for label in ("map", "optimum"):
        winner = row[label]
        require(type(winner) is str and winner in leaves, "winner path")
        require(all(ahead(winner, v, label == "optimum") for v in leaves - {winner}), label)

    def check_run(policy, width, run):
        # Check the submitted cut directly. No sort or beam replay is needed.
        require(type(run) is dict and set(run) == {"winner", "trace"}, "run keys")
        require(type(run["trace"]) is list and type(run["winner"]) is str, "run types")
        prior = {""}
        for frame in run["trace"]:
            require(prior - leaves, "extra step")
            require(type(frame) is list and all(type(u) is str for u in frame), "frame")
            pool = (prior & leaves).union(*(children[u] for u in prior))
            keep = set(frame)
            require(frame == sorted(keep) and keep <= pool, "bad transition")
            archive = pool & leaves if policy == "separate" else set()
            candidates = pool - archive
            require(archive <= keep, "lost finished path")
            require(len(keep - archive) == min(width, len(candidates)), "capacity")
            require(all(ahead(u, v, policy == "joint")
                        for u in keep - archive for v in pool - keep), "bad cut")
            prior = keep
        best = run["winner"]
        require(prior <= leaves and best in prior, "incomplete run")
        require(all(ahead(best, v, True) for v in prior - {best}), "final rank")
        return best

    runs = row["runs"]
    require(type(runs) is dict and len(runs) == 9, "run count")
    for width, target in enumerate(expected, 1):
        for policy in ("joint", "raw", "separate"):
            key = f"{policy}/{width}"
            require(key in runs, "missing run")
            actual = check_run(policy, width, runs[key])
            if policy == "joint" or size == vocab**limit:
                require(actual == target, "width witness")
            elif case == "mixed_drop":
                require(actual == "0", "control lost best leaf")

    cuts = row["stopping"]
    require(type(cuts) is dict, "stopping object")
    checked = set()
    for depth in range(1, limit):
        finished = {u for u in leaves if len(u) <= depth}
        if not finished:
            continue
        live = {u for u in mass.keys() - leaves if len(u) == depth}
        raw = any(all(mass[f] >= mass[v] for v in live) for f in finished)
        naive = any(all(score(f, v) >= 0 for v in live) for f in finished)
        bound = any(all(score(f, v, limit) >= 0 for v in live) for f in finished)
        exact = any(all(score(f, v) >= 0 for v in leaves) for f in finished)
        require(not raw or max(map(mass.get, finished)) == mass[row["map"]], "raw stop")
        require(not bound or exact, "normalised stop")
        k = str(depth)
        status = {"raw": raw, "naive": naive, "bounded": bound, "exact": exact}
        require(k in cuts and type(cuts[k]) is dict and set(cuts[k]) == set(status), "cut keys")
        require(all(cuts[k][s] is ok for s, ok in status.items()), "stop decision")
        checked.add(k)
    require(set(cuts) == checked, "extra cut")

    if case in ("greedy", "binary", "ternary"):
        require(row["map"] == expected[-1], "wrong MAP")
        require(all(mass[row["map"]] > mass[v] for v in leaves - {row["map"]}),
                "non-unique MAP")
    if case in ("fixed_drop", "mixed_drop"):
        require(row["optimum"] == expected[0] and score(*expected[:2]) > 0, "width drop")
    if case == "mixed_drop":
        require(runs["joint/2"]["trace"][1] == ["10", "11"], "eviction")
        require(all(mass[u] < mass["0"] and score(u, "0") > 0 for u in ("10", "11")),
                "strict pruning inversion")
    if case == "reversal":
        require(leaves == {"00", "100"} and mass["0"] == mass["00"]
                and mass["10"] == mass["100"], "common unit suffix")
        require(score("0", "10") < 0 and score("00", "100") > 0, "rank reversal")
    if case == "unsafe":
        require(cuts["1"]["naive"] and not cuts["1"]["exact"], "unsafe early stop")
        require(score("10", "0") > 0 and mass["10"] < mass["0"], "score gain")
    if case == "dyadic":
        require(cuts["3"]["bounded"] and mass["0"] == mass["1"], "safe stop")


def mutation_tests(row, case):
    """Change each scalar in place, then restore it even if rejection fails."""
    killed = 0

    def reject():
        nonlocal killed
        try:
            check_tree(row, case)
        except ValueError:
            killed += 1
        else:
            raise RuntimeError(f"{case} accepted a mutant")

    def visit(container):
        for key in container if isinstance(container, dict) else range(len(container)):
            old = container[key]
            if isinstance(old, (dict, list)):
                visit(old)
                continue
            if type(old) is bool:
                bad = not old
            elif type(old) is int:
                bad = old + 1
            elif "/" in old:
                bad = str(Q(old) / 2)
            else:
                bad = old[:-1] + ("1" if old.endswith("0") else "0")
            try:
                container[key] = bad
                reject()
            finally:
                container[key] = old

    visit(row)
    for key in list(row):
        old = row.pop(key)
        try:
            reject()
        finally:
            row[key] = old
    for run in row["runs"].values():
        last = run["trace"].pop()
        try:
            reject()
        finally:
            run["trace"].append(last)
    return killed


def verify(path):
    lines = path.read_bytes().splitlines(keepends=True)
    require(len(lines) == len(CASES), "missing or extra tree")
    killed = runs = stops = prefixes = 0
    for name, line in zip(CASES, lines):
        row = json.loads(line)
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        require(line == canonical.encode("ascii"), "noncanonical encoding or duplicate key")
        try:
            check_tree(row, name)
        except (ValueError, ZeroDivisionError, KeyError) as error:
            raise ValueError(f"{name} rejected ({error})") from error
        killed += mutation_tests(row, name)
        runs += len(row["runs"])
        stops += len(row["stopping"])
        prefixes += len(row["nodes"])
    print(f"beam trees={len(lines)} prefixes={prefixes} runs={runs} "
          f"stopping_cuts={stops} mutations_rejected={killed}")


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data/beam.jsonl")
    except (OSError, ValueError) as failure:
        sys.exit(f"beam verification failed ({failure})")
