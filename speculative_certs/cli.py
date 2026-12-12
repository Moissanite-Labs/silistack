"""Emit or independently recompute a canonical certificate."""

import argparse
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

from . import coupling, tree


def vector(text):
    values = []
    for token in text.split(","):
        if re.fullmatch(r"(0|[1-9][0-9]*)(/[1-9][0-9]*)?", token) is None:
            raise ValueError("expected comma-separated nonnegative rationals")
        value = Fraction(token)
        if str(value) != token:
            raise ValueError("use reduced fractions or integers, without spaces")
        values.append(value)
    return coupling.distribution(values)


def record(laws):
    if not laws:
        return {"coupling": coupling.certificate(), "tree": tree.certificate()}
    if len(laws) < 2:
        raise ValueError("provide a target and at least one draft")
    p, *drafts = map(vector, laws)
    multi = coupling.multi_draft(p, drafts)
    first = coupling.couple(p, drafts[0])
    return {
        "p": p, "drafts": drafts,
        "first": {
            "alpha": first.alpha, "tv_pq": coupling.tv(p, first.q),
            "acceptance": first.acceptance, "diagonal": first.accepted,
            "residual": first.residual, "dual_p": first.dual_p,
            "dual_q": first.dual_q, "upper_bound": first.dual_value,
        },
        "by_draft": multi.by_draft, "alpha": multi.alpha,
        "rejection": multi.rejection, "residual": multi.residual,
        "output": multi.output, "tv": coupling.tv(p, multi.output),
    }


def encode(laws):
    def rational(value):
        if type(value) is Fraction:
            return str(value)
        raise TypeError("unexpected certificate type")

    return (json.dumps(record(laws), indent=2, sort_keys=True, default=rational,
                       allow_nan=False) + "\n").encode("ascii")


def check(path, expected):
    # Exact byte equality also rejects duplicated keys and noncanonical numbers.
    with path.open("rb") as stream:
        if stream.read(len(expected) + 1) != expected:
            raise ValueError("certificate differs from recomputation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("laws", metavar="LAW", nargs="*",
                        help="target then drafts, each e.g. 1/3,0,2/3")
    parser.add_argument("--check", type=Path, help="require exact canonical file")
    args = parser.parse_args()
    try:
        data = encode(args.laws)
        if args.check is not None:
            check(args.check, data)
        else:
            sys.stdout.buffer.write(data)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0
