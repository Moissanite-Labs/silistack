"""Generate distinct, well-formed JSON lies and require semantic rejection."""

import copy
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import mutations
import native_mutations
import records


def _edit(record, value, *path):
    changed = copy.deepcopy(record)
    obj = changed
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    return records.encode(changed)


def _damage(data):
    return (bytes([int(data[:2], 16) ^ 1]).hex() + data[2:])


def changes(row):
    kind = row["kind"]
    if kind == "attention":
        req = row["proof"]["requests"][0]
        base = ("proof", "requests", 0)
        yield _edit(row, row["seed"] + 1, "seed")
        yield _edit(row, 24 - row["bits"], "bits")
        yield _edit(row, row["layout"][0]["L"] - 1, "layout", 0, "L")
        yield _edit(row, row["layout"][0]["table"][1], "layout", 0, "table", 0)
        yield _edit(row, req["slots"][1], *base, "slots", 0)
        yield _edit(row, req["scores"][0] ^ 1, *base, "scores", 0)
        yield _edit(row, req["out"][-1] ^ 1, *base, "out", -1)
        yield _edit(row, [2 * v for v in req["scaled"][0]], *base, "scaled", 0)
        yield _edit(row, 0, *base, "scaled", 1, 1)
        yield _edit(row, [1, 2 ** 63], *base, "residual")
        yield _edit(row, row["proof"]["waste"] + 1, "proof", "waste")
        yield _edit(row, row["proof"]["reserved_waste"] - 1, "proof", "reserved_waste")
    elif kind == "transition":
        state = row["state"]
        p = (state["used"] or state["free"])[0]
        yield _edit(row, state["refs"][p] + 1, "state", "refs", p)
        yield _edit(row, state["free"] + [p], "state", "free")
        yield _edit(row, _damage(state["pages"][p]), "state", "pages", p)
        yield _edit(row, state["last"][p] + 1, "state", "last", p)
        if state["cache"]:
            key, page = state["cache"][-1]
            yield _edit(row, [_damage(key), page], "state", "cache", -1)
        else:
            yield _edit(row, state["used"] + [p], "state", "used")
        if row["copy"]:
            yield _edit(row, list(reversed(row["copy"])), "copy")
        elif row["evicted"] is not None:
            yield _edit(row, (row["evicted"] + 1) % state["M"], "evicted")
        else:
            yield _edit(row, row["event"][1] + "2", "event", 1)
    elif kind == "tight_bound":
        yield _edit(row, row["proof"]["bound"] + 1, "proof", "bound")
        yield _edit(row, 2, "lengths", 0)
    elif kind == "obstruction":
        field = {"in_place_append": "overwritten", "live_eviction": "live_refs",
                 "pool_accounting": "leak", "truncated_tag": "tag"}[row["name"]]
        value = row[field]
        yield _edit(row, _damage(value) if type(value) is str else value ^ 1, field)
    elif kind == "reachability":
        for field in ("states", "transitions", "rejections", "copies"):
            yield _edit(row, row[field] - 1, field)
    else:
        raise RuntimeError("record family has no adversarial cases")


def corruptions(cases):
    total = 0
    for row in cases:
        valid = records.encode(row)
        records.check_line(valid, row)
        seen = set()
        for raw in changes(row):
            if raw in seen or valid == raw:
                raise RuntimeError("duplicate or ineffective edit")
            seen.add(raw)
            try:
                records.check_line(raw, row)
            except ValueError:
                total += 1
                continue
            raise RuntimeError(f"accepted corruption in row {row['index']}")
    if total < 500:
        raise RuntimeError("insufficient corruptions")
    return total


def run(cases):
    a, b = mutations.run()
    c = native_mutations.run()
    print(f"mutants killed={a + b + c} (attention={a}, pool={b}, native={c})")
    print(f"corrupt records rejected={corruptions(cases)}")


if __name__ == "__main__":
    run(records.expected())
