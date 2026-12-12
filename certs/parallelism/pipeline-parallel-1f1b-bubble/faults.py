"""Fault injection against the semantic checks, independently of file hashes."""
from copy import deepcopy

import gradients
from certificates import certify, check_claims
from corpus import record
from schedules import schedule


def reject(function, *args, reason=None):
    try:
        function(*args)
    except ValueError as error:
        if reason is not None and reason != str(error):
            raise RuntimeError(f"expected {reason}, got {error}") from error
        return
    raise RuntimeError(f"undetected fault in {function.__name__}")


def mutations():
    count = gradients.mutations()
    args = ("1F1B", 2, 3, 1, (1, 1, 1))
    good = schedule(*args)
    certify(*args, good)
    wrong = [
        (good[:-1], "event count"),
        ([good[0], *good[:-1]], "duplicate"),
        (good[::-1], "clock"),
        (schedule("GPipe", *args[1:]), "local order"),
        ([(s, j, o, t+1, u+1) for s, j, o, t, u in good], "avoidable delay"),
    ]
    for index, value, reason in ((0, -1, "identity"), (1, 3, "identity"),
                                 (2, "X", "identity"), (3, False, "noninteger event"),
                                 (3, -1, "clock"), (4, 2, "duration")):
        row = list(good[0])
        row[index] = value
        wrong.append(([row, *good[1:]], reason))
    # Shift both ends. This preserves duration, so each edge is tested directly.
    for key, start, reason in (
            ((1, 0, "F"), 0, "forward edge"),
            ((1, 0, "B"), 1, "local backward edge"),
            ((0, 0, "W"), 4, "weight edge"),
            ((0, 0, "B"), 2, "backward edge"),
            ((0, 0, "B"), 3, "fused signal"),
            ((0, 0, "W"), 6, "broken backward pair"),
            ((0, 1, "F"), 0, "overlap")):
        rows = [(*key, start, start+1) if row[:3] == key else row for row in good]
        wrong.append((sorted(rows, key=lambda e: e[3]), reason))
    for rows, reason in wrong:
        reject(certify, *args, rows, reason=reason)
    count += len(wrong)
    for bad in (("GPipe", 1, 3), ("1F1B", 3, 2), ("Unknown", 2, 2),
                ("Interleaved", 2, 2, 1), ("ZB-H1", 2, 2, 1, (1, 0, 1)),
                ("GPipe", 2, 3, 1, (1, 1, 1), (2, (1, 2, 3)))):
        reject(schedule, *bad)
        count += 1

    # Corrupt one claim at a time and re-derive it from the original events.
    for name, v in (("GPipe", 1), ("1F1B", 1), ("Interleaved", 3),
                    ("ZB-H1", 1), ("ZB-H2", 1)):
        spec = name, 4, 8, v, (1, 1, 1)
        row = record(*spec)
        if name == "1F1B":
            for wrong_type in (True, 1.0):
                altered = deepcopy(row["certificate"])
                altered["peaks"][-1] = wrong_type
                reject(check_claims, spec, row["events"], altered, reason="certificate mismatch")
                count += 1
        for field in row["certificate"]:
            altered = deepcopy(row["certificate"])
            if isinstance(altered[field], list):
                altered[field][-1] += 1
            elif isinstance(altered[field], int):
                altered[field] += 1
            else:
                altered[field] = "99/100"
            reject(check_claims, spec, row["events"], altered, reason="certificate mismatch")
            count += 1
    return count
