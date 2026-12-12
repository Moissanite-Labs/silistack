"""Check a schedule from its event log, with no dependency on its producer."""

from fractions import Fraction


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _positive(value):
    _require(type(value) is int and value > 0, "expected a positive integer")
    return value


def _array(value, length):
    _require(type(value) is list and len(value) == length, "wrong array shape")
    return value


def _time(value):
    _require(type(value) is str, "time must be a string")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid time") from exc
    _require(str(result) == value and result >= 0, "noncanonical or negative time")
    return result


def _match(actual, expected, label):
    # JSON booleans and floating-point values can compare equal to integers.
    _require(type(actual) is type(expected), f"wrong type for {label}")
    if type(expected) is list:
        _array(actual, len(expected))
        for item, target in zip(actual, expected):
            _match(item, target, label)
    else:
        _require(actual == expected, f"incorrect {label}")


def verify_trace(row):
    """Reject the first illegal transition or incorrect metric with ValueError."""
    fields = {"policy", "budget", "cap", "hardware", "active", "arrivals",
              "events", "ttft", "itl", "worst", "violations", "slo"}
    _require(type(row) is dict and row.keys() == fields, "wrong trace fields")
    policy = row["policy"]
    _require(type(policy) is str and policy in ("chunk", "prefill", "decode"),
             "unknown scheduling policy")
    cap = _positive(row["cap"])
    budget = _positive(row["budget"])
    _require(budget <= cap if policy == "chunk" else budget == cap, "invalid budget")
    rate, weights, kv_bytes, bandwidth = map(_positive, _array(row["hardware"], 4))
    limit = _time(row["slo"])
    _require(limit > 0, "nonpositive latency limit")
    for field in ("active", "arrivals", "events"):
        _require(type(row[field]) is list and row[field], f"missing {field}")

    # Index per-stream state by permanent ID. Deferred prompts have no pending
    # decode steps until the iteration that emits their first output.
    first_new = len(row["active"])
    count = first_new + len(row["arrivals"])
    _require(cap >= count, "too few token slots for concurrent streams")
    context = [0] * count
    pending = [0] * count
    outputs = [[] for _ in range(count)]
    for stream, item in enumerate(row["active"]):
        context[stream], pending[stream] = map(_positive, _array(item, 2))
        outputs[stream].append(Fraction(0))

    arrival = []
    for item in row["arrivals"]:
        when, length, tokens = _array(item, 3)
        _positive(length)
        _positive(tokens)
        _require(policy == "chunk" or length <= cap, "prompt exceeds token cap")
        arrival.append(_time(when))
    _require(arrival == sorted(arrival), "out-of-order arrivals")

    now = Fraction(0)
    head = first_new
    for index, event in enumerate(row["events"]):
        ready = [i for i, steps in enumerate(pending) if steps]
        _require(ready or head < count, "extra event after drain")
        if not ready:
            now = max(now, arrival[head - first_new])

        prompt = -1
        size = prefix = 0
        if head < count and arrival[head - first_new] <= now:
            if policy == "prefill":
                ready = []
            if policy == "chunk" or not ready:
                prompt = head
                prefix = context[head]
                _, length, tokens = row["arrivals"][head - first_new]
                size = min(length - prefix, budget, cap - len(ready))

        total = size + len(ready)
        reads = prefix + sum(context[i] for i in ready)
        duration = max(Fraction(total, rate), Fraction(weights + kv_bytes * reads, bandwidth))
        end = now + duration
        _match(event, [str(now), str(end), ready, prompt, size, total, reads],
               f"event {index}")

        for i in ready:
            pending[i] -= 1
            context[i] += 1
            outputs[i].append(end)
        if prompt >= 0:
            context[prompt] += size
            if context[prompt] == length:
                outputs[prompt].append(end)
                context[prompt] += 1
                pending[prompt] = tokens - 1
                head += 1
        now = end

    _require(head == count and not any(pending), "unfinished trace")
    first = [str(outputs[i][0] - arrival[i - first_new]) for i in range(first_new, count)]
    gaps = [[b - a for a, b in zip(times, times[1:])] for times in outputs]
    all_gaps = [gap for stream in gaps for gap in stream]
    _match(row["ttft"], first, "first-token latency")
    _match(row["itl"], [list(map(str, stream)) for stream in gaps], "token gaps")
    _match(row["worst"], str(max(all_gaps)), "worst gap")
    _match(row["violations"], sum(gap > limit for gap in all_gaps), "violation count")
