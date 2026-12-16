"""Check sparse recovery and obstruction certificates directly from the atoms."""

from fractions import Fraction as Q
from itertools import combinations
from math import comb


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rational(s):
    require(type(s) is str, "rational must be text")
    try:
        q = Q(s)
    except ZeroDivisionError as error:
        raise ValueError("zero denominator") from error
    require(str(q) == s, "noncanonical rational")
    return q


def vector(seq, length):
    require(type(seq) is list and len(seq) == length, "vector length")
    return [rational(s) for s in seq]


def integer(n):
    require(type(n) is int, "integer required")
    return n


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), Q(0))


def solve(a, b):
    """Solve a square system with exact pivots. Reject deficient supports."""
    n = len(b)
    rows = [row + [value] for row, value in zip(a, b, strict=True)]
    for j in range(n):
        p = next((i for i in range(j, n) if rows[i][j]), None)
        require(p is not None, "singular support Gram matrix")
        rows[p], rows[j] = rows[j], rows[p]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(n):
            if i != j and rows[i][j]:
                rows[i] = [x - rows[i][j] * y for x, y in zip(rows[i], rows[j])]
    return [row[n] for row in rows]


def binary32(x):
    """Exact value of a finite binary32 result, nearest with ties to even."""
    if x == 0:
        return Q(0)
    magnitude = abs(x)
    e = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Q(2) ** e:
        e -= 1
    # Subnormals have the same step as numbers in the lowest normal binade.
    step = Q(2) ** max(-149, e - 23)
    n, r = divmod(magnitude, step)
    if 2 * r > step or (2 * r == step and n % 2):
        n += 1
    rounded = n * step
    require(rounded < Q(2) ** 128, "binary32 overflow")
    return rounded if x > 0 else -rounded


def rounded_dot(a, b):
    acc = Q(0)
    for x, y in zip(a, b, strict=True):
        acc = binary32(acc + binary32(x * y))
    return acc


class Case:
    def __init__(self, row):
        self.row = row
        require(type(row["z"]) is list, "code")
        self.m = len(row["z"])
        self.z = vector(row["z"], self.m)
        self.active = [i for i, z in enumerate(self.z) if z]
        self.inactive = [i for i, z in enumerate(self.z) if not z]
        self.k = len(self.active)
        require(self.m >= 2 and self.k and min(self.z) >= 0, "nonnegative code")
        if "k" in row:
            require(integer(row["k"]) == self.k, "support size")
        self.lo = min(self.z[i] for i in self.active)
        self.hi = max(self.z)

        require(type(row["w"]) is list and row["w"], "dictionary")
        self.w = [vector(r, self.m) for r in row["w"]]
        self.atoms = list(zip(*self.w, strict=True))
        self.gram = [[dot(a, b) for b in self.atoms] for a in self.atoms]
        self.c = rational(row["c"])
        require(self.c > 0 and all(g[i] == self.c for i, g in enumerate(self.gram)),
                "positive equal squared norms")
        self.mu2 = max((g[j] / self.c) ** 2 for i, g in enumerate(self.gram)
                       for j in range(i))
        require(self.mu2 == rational(row["peak2"]), "squared coherence")
        self.x = self.decode(self.z)
        self.corr = self.encode(self.x)
        require(self.x == vector(row["x"], len(self.w)), "activation")
        require(self.corr == vector(row["corr"], self.m), "correlations")

    def decode(self, z):
        return [dot(r, z) for r in self.w]

    def encode(self, x):
        return [dot(a, x) for a in self.atoms]

    def lift(self, support, coeff):
        z = [Q(0)] * self.m
        for i, value in zip(support, coeff, strict=True):
            z[i] = value
        return z

    def restrict(self, support):
        return [[self.gram[i][j] for j in support] for i in support]

    def jump(self):
        tau = rational(self.row["tau"])
        require(tau > 0, "positive threshold")
        jump = [y if y > tau else Q(0) for y in self.corr]
        require(jump == vector(self.row["jump"], self.m), "JumpReLU scores")
        return tau, [i for i, y in enumerate(jump) if y]

    def gershgorin(self):
        # At each centre, the t largest absolute edges maximise the t-term sum.
        edges = [sorted((abs(y) for j, y in enumerate(g) if j != i), reverse=True)
                 for i, g in enumerate(self.gram)]
        babel = [max(sum(e[:t], Q(0)) for e in edges) / self.c
                 for t in range(self.k + 1)]
        require([b * b for b in babel] == vector(self.row["babel"], self.k + 1),
                "squared Babel function")
        for t, b in enumerate(babel):
            require(b * b <= t * t * self.mu2, "Babel bound")
        radius = self.c * babel[self.k - 1]
        require(radius < self.c, "positive lower restricted bound")
        count = 0
        attained = False
        for support in combinations(range(self.m), self.k):
            count += 1
            # For either sign, radius I ± (G_S - cI) is a sum of
            # |g_ij| (e_i ± sign(g_ij)e_j)(...)^T and the diagonal below.
            # Matching coefficients certifies both forms for every real u.
            for i in support:
                slack = radius
                for j in support:
                    if j != i:
                        slack -= abs(self.gram[i][j])
                require(slack >= 0, "negative diagonal remainder")
                attained |= slack == 0
        require(attained and count == comb(self.m, self.k)
                and count == integer(self.row["supports"]), "support coverage")
        # For G_S a = W_S^T w_j the reverse triangle inequality gives
        # (c - radius) ||a||_1 <= ||W_S^T w_j||_1 <= c Babel(k).
        bound = self.c * babel[self.k] / (self.c - radius)
        require(bound < 1, "uniform exact recovery bound")
        return bound

    def omp(self):
        require(type(self.row["omp"]) is list, "selection list")
        trace = [integer(i) for i in self.row["omp"]]
        require(len(trace) == self.k, "selection count")
        residual = self.x
        chosen = []
        for i in trace:
            scores = self.encode(residual)
            require(any(residual), "premature termination")
            require(all(scores[j] == 0 for j in chosen), "orthogonality")
            # max() returns the first index in a tie.
            require(i == max(range(self.m), key=lambda j: abs(scores[j])),
                    "wrong OMP selection")
            require(i in self.active and i not in chosen and
                    abs(scores[i]) > max(abs(scores[j]) for j in self.inactive),
                    "OMP separation")
            chosen.append(i)
            coeff = solve(self.restrict(chosen), [self.corr[j] for j in chosen])
            estimate = self.lift(chosen, coeff)
            residual = [x - y for x, y in zip(self.x, self.decode(estimate))]
        require(not any(residual) and estimate == self.z, "OMP residual")
        require(estimate == vector(self.row["zhat"], self.m), "final coefficients")

    def dual(self, bound):
        gram = self.restrict(self.active)
        for j in self.inactive:
            # Every residual in span(W_S) correlates with j by this linear
            # combination of its active scores. Strict l1 norm excludes j.
            weights = solve(gram, [self.gram[i][j] for i in self.active])
            require(sum(map(abs, weights)) <= bound, "exact recovery condition")
        signs = [Q(1)] * self.k
        v = self.decode(self.lift(self.active, solve(gram, signs)))
        require(v == vector(self.row["v"], len(self.w)), "dual witness")
        scores = self.encode(v)
        require([scores[i] for i in self.active] == signs, "dual signs")
        margin = 1 - max(abs(scores[j]) for j in self.inactive)
        require(margin > 0 and margin == rational(self.row["margin"]), "dual margin")
        require(dot(self.x, v) == sum(self.z), "basis pursuit duality gap")

    def pursuit(self):
        require(self.inactive, "need an inactive atom")
        factor = (2 * self.k - 1) ** 2 * self.mu2
        require(factor < 1, "mutual incoherence")
        require((factor * self.hi ** 2 < self.lo ** 2)
                == (self.row["kind"] == "recovery"), "dynamic range")
        bound = self.gershgorin()
        self.omp()
        self.dual(bound)

    def recovery(self):
        self.pursuit()
        tau, selected = self.jump()
        # Inactive scores are at most k*c*mu*hi. Active scores are at least
        # c*lo - (k-1)*c*mu*hi. Compare without extracting a square root.
        gap = self.c * self.lo - tau
        scale2 = (self.c * self.hi) ** 2 * self.mu2
        require(self.k ** 2 * scale2 < tau ** 2 and gap > 0
                and (self.k - 1) ** 2 * scale2 < gap ** 2, "threshold interval")
        require(selected == self.active, "JumpReLU support")
        fit = solve(self.restrict(selected), [self.corr[j] for j in selected])
        require(self.lift(selected, fit) == self.z, "support refit residual")

    def collision(self):
        other = vector(self.row["other"], self.m)
        require(min(other) >= 0 and 0 < sum(bool(y) for y in other) <= self.k,
                "second sparse code")
        require(self.z != other and self.decode(other) == self.x, "collision")
        require((2 * self.k - 1) ** 2 * self.mu2 >= 1, "incoherence boundary")

    def threshold(self):
        require(self.inactive and
                (self.k - 1) ** 2 * self.mu2 * self.hi ** 2 < self.lo ** 2,
                "active positivity hypothesis")
        _, selected = self.jump()
        weakest = min(self.corr[i] for i in self.active)
        strongest = max(self.corr[j] for j in self.inactive)
        require(0 < weakest <= strongest, "no separating threshold")
        require(set(self.active) < set(selected), "false positive")

    def shrinkage(self):
        lam = rational(self.row["lam"])
        require(0 < lam < self.c * self.lo, "strict shrinkage interval")
        alpha = self.m * self.c / len(self.w)
        require(all(dot(a, b) == (alpha if i == j else 0)
                    for i, a in enumerate(self.w) for j, b in enumerate(self.w)),
                "tight dictionary")
        require(all(self.gram[i][j] == 0 for i, j in combinations(self.active, 2)),
                "orthogonal active atoms")
        optimum = vector(self.row["optimum"], self.m)
        require(optimum == [max(Q(0), z - lam / self.c) for z in self.z],
                "shrunk coefficients")
        residual = [x - y for x, y in zip(self.x, self.decode(optimum))]
        kkt = self.encode(residual)
        require(all(kkt[i] == lam for i in self.active) and
                all(abs(kkt[j]) < lam for j in self.inactive), "strict KKT")
        loss = dot(residual, residual) / 2
        require(loss == self.k * lam ** 2 / (2 * self.c) == rational(self.row["loss"]),
                "reconstruction loss")
        require(loss + lam * sum(optimum) < lam * sum(self.z), "objective decrease")
        order = sorted(range(self.m), key=self.corr.__getitem__, reverse=True)
        keep = order[:self.k]
        top = self.lift(keep, [self.corr[i] / self.c for i in keep])
        jump = [y / self.c if y > lam else Q(0) for y in self.corr]
        require(top == vector(self.row["topk"], self.m) == jump == self.z,
                "unbiased threshold and top-k codes")
        require(self.decode(top) == self.x, "top-k reconstruction")

    def binary32(self):
        tau = rational(self.row["tau"])
        require(tau > 0 and all(binary32(x) == x for values in
                                [*self.w, self.z, self.x, [tau]] for x in values),
                "exactly representable inputs")
        exact = [i for i, y in enumerate(self.corr) if y > tau]
        require(exact == self.active, "exact threshold support")
        rounded = [rounded_dot(a, self.x) for a in self.atoms]
        require(rounded == vector(self.row["rounded"], self.m), "rounded scores")
        j = integer(self.row["index"])
        require(j in self.inactive and self.corr[j] < tau < rounded[j],
                "strict binary32 crossing")


_SCHEMAS = {
    "recovery": (Case.recovery, "k babel supports tau jump omp zhat v margin"),
    "pursuit": (Case.pursuit, "k babel supports omp zhat v margin"),
    "collision": (Case.collision, "k other"),
    "threshold": (Case.threshold, "k tau jump"),
    "shrinkage": (Case.shrinkage, "lam optimum loss topk"),
    "binary32": (Case.binary32, "tau rounded index"),
}


def verify(row):
    """Reject malformed records and any failed certificate with ValueError."""
    require(type(row) is dict and type(row.get("kind")) is str
            and row["kind"] in _SCHEMAS, "recovery certificate kind")
    check, fields = _SCHEMAS[row["kind"]]
    common = {"name", "kind", "w", "z", "x", "c", "corr", "peak2"}
    require(set(row) == common.union(fields.split()), "recovery fields")
    require(type(row["name"]) is str and row["name"].strip(), "recovery name")
    check(Case(row))
