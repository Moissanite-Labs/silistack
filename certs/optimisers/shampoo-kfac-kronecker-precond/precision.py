"""Failure of factorwise binary32 Gauss–Jordan inversion on exact inputs.

Every non-zero operand and result here is in the normal range. Products
and subtractions round separately. There are no row exchanges.
"""

from exact import Q, det, eye, inv, kron, minors, mm, require, spd, tr

LEFT = [[2, 1], [1, 1]]
RIGHT = {
    "binary32_indefinite": [[12469, 6888], [6888, 3805]],
    "binary32_asymmetric": [[14125, 7443], [7443, 3922]],
}
KINDS = dict.fromkeys(RIGHT, "counterexample")


def nearest(x):
    """Round an exact quotient to 24 significant bits, ties to even."""
    if x == 0:
        return Q(0)
    e = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < Q(2)**e:
        e -= 1
    require(-126 <= e <= 127, "outside normal range")
    step = Q(2)**(e-23)
    y = round(Q(x, step))*step
    require(abs(y) < 2**128, "overflow")
    return y


def eliminate(a):
    rows = [row + unit for row, unit in zip(a, eye(2))]
    for i, j in ((0, 1), (1, 0)):
        pivot = rows[i][i]
        rows[i] = [nearest(Q(x, pivot)) for x in rows[i]]
        rows[j] = [nearest(y - nearest(rows[j][i]*x))
                   for x, y in zip(rows[i], rows[j])]
    return pivot, [row[2:] for row in rows]


def norm(a):
    return max(sum(map(abs, row)) for row in a)


def generate():
    records = {}
    for key, b in RIGHT.items():
        k = kron(LEFT, b)
        inverse = inv(k)
        pivot, right = eliminate(b)
        rounded = kron(eliminate(LEFT)[1], right)
        records[key] = {
            "left": [row[:] for row in LEFT], "right": [row[:] for row in b],
            "inverse": inverse,
            "leading_minors": minors(k), "inverse_minors": minors(inverse),
            "condition_infinity": norm(k)*norm(inverse),
            "exact_pivot": Q(det(b), b[0][0]), "binary32_pivot": pivot,
            "binary32_inverse": [[nearest(x) for x in row] for row in rounded],
        }
    return records


def checked_round(x):
    """Find adjacent dyadics independently by scaling, then compare distances."""
    if x == 0:
        return Q(0)
    require(Q(2)**-126 <= abs(x) < 2**128, "normal operand")
    step = Q(1)
    while step*2**24 <= abs(x):
        step *= 2
    while step*2**23 > abs(x):
        step *= Q(1, 2)
    lower, remainder = divmod(x, step)
    if 2*remainder > step or (2*remainder == step and lower % 2):
        lower += 1
    require(abs(lower*step) < 2**128, "normal result")
    return lower*step


def solve(factor):
    """Check the scalar equations for both columns of a two by two solve."""
    (a, b), (_, c) = factor
    r = checked_round
    u, v = r(Q(b, a)), r(Q(1, a))
    pivot = r(c - r(b*u))
    y, z = r(Q(r(-b*v), pivot)), r(Q(1, pivot))
    return pivot, [[r(v - r(u*y)), -r(u*z)], [y, z]]


def verify(records):
    # Exercise both midpoint parities and both signs at the normal range limits.
    for exponent in (-126, 0, 127):
        ulp = Q(2)**(exponent-23)
        for sign in (-1, 1):
            for offset, rounded in ((1, 0), (3, 2)):
                x = sign * (2**23 + Q(offset, 2)) * ulp
                target = sign * (2**23 + rounded) * ulp
                require(nearest(x) == checked_round(x) == target, "midpoint parity")
    require(records.keys() == KINDS.keys(), "precision inventory")
    for key, b in RIGHT.items():
        rec = records[key]
        require(rec["left"] == LEFT and rec["right"] == b, "input factors")
        k, h = kron(LEFT, b), rec["inverse"]
        require(spd(LEFT) and spd(b) and spd(k) and spd(h), "Sylvester test")
        require(rec["leading_minors"] == minors(k) and
                rec["inverse_minors"] == minors(h), "minor values")
        require(mm(h, k) == eye(4) == mm(k, h), "exact inverse")
        require(all(checked_round(x) == x for a in (LEFT, b, k, h)
                    for row in a for x in row), "exact representability")
        require(norm(k)*norm(h) == rec["condition_infinity"] > 2**31,
                "infinity norm condition number")
        pivot, right = solve(b)
        exact = b[1][1] - Q(b[1][0]**2, b[0][0])
        require(rec["exact_pivot"] == exact > 0 > pivot == rec["binary32_pivot"],
                "Schur complement sign reversal")
        p = rec["binary32_inverse"]
        product = kron(solve(LEFT)[1], right)
        require(p == [[checked_round(x) for x in row] for row in product],
                "rounded Kronecker inverse")
        if key == "binary32_indefinite":
            # A negative determinant on the first coordinate plane gives
            # Rayleigh quotients of both signs for the full symmetric matrix.
            require(p == tr(p) and p[1][1] == -4096 and minors(p)[1] < 0,
                    "indefinite symmetric inverse")
        else:
            require(p[0][1] - p[1][0] == Q(1, 4096), "loss of symmetry")


def mutations():
    for key in KINDS:
        for field in ("left", "right", "inverse", "binary32_inverse"):
            yield key, (field, 0, 1)
        for field in ("leading_minors", "inverse_minors"):
            yield key, (field, 2)
        for field in ("condition_infinity", "exact_pivot", "binary32_pivot"):
            yield key, (field,)
