"""Paired expression replacements. Each match is local to one real function."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    function: str
    before: str
    after: str

    def apply(self, source, native):
        def syntax(expr):
            if native:
                return expr.replace("//", "/")
            return expr.replace(" || ", " or ").replace(" && ", " and ")

        old, new = syntax(self.before), syntax(self.after)
        if source.count(old) != 1:
            raise ValueError(f"expected one match for {old!r} in {self.function}")
        return source.replace(old, new)


def edits():
    def replace(old, *alternatives):
        return [Edit(target, old, expr) for expr in alternatives]

    target = "scan"
    yield from replace("p[i] < q[i]", "p[i] > q[i]", "p[i] == q[i]", "p[i] != q[i]")
    yield from replace("accepted += a", "accepted = a", "accepted -= a",
                       "accepted += p[i]", "accepted += q[i]", "accepted += prefix")
    yield from replace("p[i] - a", "p[i] + a", "a - p[i]", "q[i] - a", "p[i] - q[i]",
                       "p[i] - accepted", "p[i] - prefix", "a", "p[i]", "0")
    yield from replace("prefix += res[i]", "prefix = res[i]", "prefix -= res[i]",
                       "prefix += p[i]", "prefix += q[i]", "prefix += a",
                       "prefix += accepted")

    target = "draw"
    for op in ("<", ">", ">=", "==", "!="):
        yield from replace("cdf[mid] <= ticket", f"cdf[mid] {op} ticket")
    yield from replace("return lo", "return hi + 1", "return 0", "return lo // 2")

    target = "verify"
    for name in ("sp", "sq", "z"):
        item = {"sp": "p[i]", "sq": "q[i]", "z": "res[i]"}[name]
        alternatives = [f"{name} = {item}", f"{name} += 1"]
        for other in ("p[i]", "q[i]", "res[i]", "cdf[i]"):
            if item != other:
                alternatives.append(f"{name} += {other}")
        yield from replace(f"{name} += {item}", *alternatives)
    for name in ("sp", "sq", "z", "overlap"):
        yield from replace(f"{name} > d", f"{name} >= d", f"{name} < d")
    yield from replace("cdf[i] != z", "cdf[i] == z", "cdf[i] > z", "cdf[i] < z",
                       "cdf[i] != sp", "cdf[i] != sq", "cdf[i] != res[i]", "0")
    yield from replace("p[i] > q[i]", "p[i] < q[i]", "p[i] == q[i]", "p[i] != q[i]")
    yield from replace("p[i] - q[i]", "p[i] + q[i]", "q[i] - p[i]", "p[i]", "q[i]",
                       "overlap", "d - q[i]")
    yield from replace("res[i] != diff", "res[i] == diff", "p[i] != diff",
                       "q[i] != diff", "cdf[i] != diff")
    yield from replace("sp != d || sq != d", "(sp != d && sq != d)",
                       "sq != d", "sp != d", "sp == d || sq != d", "sp != d || sq == d")
    yield from replace("overlap + z != d", "overlap - z != d", "overlap + z == d",
                       "overlap + sp != d", "overlap + sq != d", "overlap != d")
    yield from replace("p[i] < q[i]", "p[i] > q[i]", "p[i] == q[i]", "p[i] != q[i]")
    yield from replace("q[i] * h * a", "p[i] * h * a", "a * h * a", "q[i] * b * a",
                       "q[i] * z * a", "q[i] * h + a", "q[i] + h * a", "q[i] * a",
                       "q[i] * h * a + 1", "d * h * a", "overlap * h * a")
    yield from replace("(d - overlap) * b * res[i]", "overlap * b * res[i]",
                       "d * b * res[i]", "(d - overlap) * h * res[i]",
                       "(d - overlap) * b * cdf[i]", "(d - overlap) * b * p[i]",
                       "(d - overlap) * b * q[i]", "(d - overlap) * b + res[i]",
                       "(d - overlap) * res[i]", "b * res[i]", "b * res[i] * a")
    yield from replace("direct + fallback", "direct - fallback", "direct * fallback")
    yield from replace("p[i] * b * h", "q[i] * b * h", "a * b * h", "p[i] * h * h",
                       "p[i] * b * b", "p[i] * b", "p[i] * h", "p[i] * b + h",
                       "p[i] + b * h", "p[i] * b * z", "p[i] * b * overlap")

    target = "emit"
    yield from replace("rank >= d * h", "rank >= d * (h - 1)", "rank <= d * h",
                       "rank >= d + h", "rank >= d", "rank >= d * r")
    yield from replace("rank // h", "rank % h", "rank // d", "rank % d", "rank")
    yield from replace("ticket - start < p[j]", "ticket - start <= p[j]",
                       "ticket - start > p[j]", "ticket - start == p[j]",
                       "ticket - start != p[j]", "ticket + start < p[j]",
                       "ticket - start < qc[j]", "ticket - start < cdf[j]")
    yield from replace("rank % h", "rank % d", "rank // h", "ticket % h", "0")

    target = "cell"
    yield from replace("p[i] < q[i]", "p[i] > q[i]", "p[i] == q[i]", "p[i] != q[i]")
    yield from replace("p[i] - diag", "q[i] - diag", "p[j] - diag", "p[i] + diag",
                       "p[i]", "diag", "p[i] - q[i]")
    yield from replace("q[j] > p[j]", "q[j] < p[j]", "q[j] == p[j]", "q[j] != p[j]")
    yield from replace("q[j] - p[j]", "q[j] + p[j]", "p[j] - q[j]", "q[i] - p[j]",
                       "q[j] - p[i]", "q[j]", "p[j]")
    yield from replace("i == j", "i != j", "i < j", "i > j", "i <= j", "i >= j")
    yield from replace("diag * h", "diag + h", "deficit * h", "excess * h",
                       "diag * h + 1", "p[i] * h", "q[j] * h")
    yield from replace("deficit * excess", "deficit + excess", "deficit - excess",
                       "diag * excess + deficit", "deficit * diag + excess")
