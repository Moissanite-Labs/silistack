"""Replay targeted forgeries through the same reader used for the public data."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cases import cases
from certify import DATA, InvalidRecord, canonical, verify_line


def changed(vector, index, delta):
    result = vector.copy()
    result[index] = str(Q(result[index]) + delta)
    return result


def forgeries(row):
    inp = row["input"]
    yield "new score", canonical(row | {"input": inp | {"scores": changed(inp["scores"], 0, 1)}})
    yield "new mask", canonical(row | {"input": inp | {"mask": inp["mask"] | {"sinks": 99}}})
    yield "wrong mass", canonical(row | {"ell": str(Q(row["ell"]) + 1)})
    yield "wrong moment", canonical(row | {"o": changed(row["o"], -1, Q(1, 11))})
    yield "wrong dP", canonical(row | {"dp": changed(row["dp"], 0, -1)})
    if row["output"] is None:
        yield "invented output", canonical(row | {"output": row["o"]})
        yield "invented maximum", canonical(row | {"m": "-1"})
        return
    yield "wrong maximum", canonical(row | {"m": str(Q(row["m"]) - 1)})
    yield "wrong output", canonical(row | {"output": changed(row["output"], 0, -1)})
    yield "wrong D", canonical(row | {"D": str(-1 - 2 * abs(Q(row["D"])))})
    yield "nonzero sum", canonical(row | {"ds": changed(row["ds"], 0, Q(1, 49))})
    ds = changed(changed(row["ds"], 0, -1), -1, 1)
    yield "zero sum forgery", canonical(row | {"ds": ds})
    # Move mass between visible keys while keeping probabilities nonnegative.
    p = row["p"]
    i, j = [k for k, value in enumerate(p) if Q(value)][:2]
    delta = Q(p[i]) / 2
    yield "simplex forgery", canonical(row | {"p": changed(changed(p, i, -delta), j, delta)})
    yield "same ratio", canonical(row | {
        "ell": str(2 * Q(row["ell"])), "o": [str(2 * Q(x)) for x in row["o"]],
    })


def malformed(line):
    obj = json.loads(line)
    yield b""
    yield line[:-1]
    yield line + line
    yield b" " + line
    yield b'{"D":null,' + line[1:]
    yield b'{"m":NaN}\n'
    yield line.replace(b'"D"', b'"\xff"', 1)
    yield canonical(obj | {"debug": True})
    yield canonical({k: v for k, v in obj.items() if k != "ell"})
    yield canonical(obj | {"ell": True})
    yield canonical(obj | {"m": obj["m"] + "/1"})
    yield canonical(obj | {"p": obj["p"][:-1]})
    yield canonical(obj | {"input": obj["input"] | {"shift": "1/0"}})
    yield b"[" * 2000 + b"]" * 2000 + b"\n"
    yield b"x" * 131073


def main():
    rejected = set()

    def reject(label, line, case):
        if line in rejected:
            raise RuntimeError(f"duplicate corruption {label}")
        try:
            verify_line(line, case)
        except InvalidRecord:
            rejected.add(line)
            return
        raise RuntimeError(f"accepted {label} in {case.name}")

    lines = (DATA / "certificates.jsonl").read_bytes().splitlines(keepends=True)
    for i, (case, line) in enumerate(zip(cases(), lines, strict=True)):
        verify_line(line, case)
        for label, forged in forgeries(json.loads(line)):
            reject(label, forged, case)
        if i == 0:
            for forged in malformed(line):
                reject("malformed", forged, case)
    count = len(rejected)
    if count < 500:
        raise RuntimeError("insufficient corruption coverage")
    print(f"corruptions={count} rejected={count} accepted=0 controls={len(lines)}")


if __name__ == "__main__":
    main()
