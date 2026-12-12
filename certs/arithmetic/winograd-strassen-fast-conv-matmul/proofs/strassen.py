"""Seven block products, interpreted in the free associative ring and over Z."""

from fractions import Fraction

# A and B have row-major entries a,b,c,d and e,f,g,h respectively.
LEFT = [
    [1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1],
    [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1],
]
RIGHT = [
    [1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1], [-1, 0, 1, 0],
    [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1],
]
OUTPUT = [
    [1, 0, 0, 1, -1, 0, 1],
    [0, 0, 1, 0, 1, 0, 0],
    [0, 1, 0, 1, 0, 0, 0],
    [1, -1, 1, 0, 0, 1, 0],
]


def require(test, message):
    if not test:
        raise ValueError(message)


def collect(terms):
    result = {}
    for word, coefficient in terms:
        result[word] = result.get(word, 0) + coefficient
    return {word: c for word, c in result.items() if c}


def expand(left, right, output, swap=False):
    products = []
    for index, (u, v) in enumerate(zip(left, right)):
        products.append(collect(
            ("fa" if swap and index == 2 and x + y == "af" else x + y, i * j)
            for x, i in zip("abcd", u) for y, j in zip("efgh", v)
        ))
    words = [collect((word, c * w) for w, p in zip(row, products)
                     for word, c in p.items()) for row in output]
    return products, words


def blocks(matrix):
    b = len(matrix) // 2
    return [[row[j:j+b] for row in matrix[i:i+b]]
            for i in (0, b) for j in (0, b)]


def assemble(parts):
    return [x + y for i in (0, 2) for x, y in zip(parts[i], parts[i+1])]


def linear(weights, matrices):
    n = len(matrices[0])
    return [[sum(w * m[i][j] for w, m in zip(weights, matrices) if w)
             for j in range(n)] for i in range(n)]


def direct(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)]
            for row in a]


def multiply(a, b, scheme, depth, swap=False):
    """Run the factorisation and count actual integer products at the leaves."""
    if depth == 0:
        return direct(a, b), len(a) ** 3, []
    x, y = blocks(a), blocks(b)
    products, count = [], 0
    for u, v in zip(scheme["left"], scheme["right"]):
        p, size, _ = multiply(linear(u, x), linear(v, y), scheme, depth - 1)
        products.append(p)
        count += size
    if swap:
        # Replace just af after distributing a(f-h). No other word changes.
        products[2] = linear([1, -1], [direct(y[1], x[0]), direct(x[0], y[3])])
    return assemble([linear(row, products) for row in scheme["output"]]), count, products


def example(scheme):
    a = [[0, 1, 2, 1], [0, 0, 3, -1], [2, -1, 1, 0], [3, 4, -1, 1]]
    b = [[1, 3, 0, 0], [-1, 1, 1, 0], [2, -3, 1, -2], [0, 2, 3, 1]]
    correct, _, products = multiply(a, b, scheme, 1)
    incorrect, _, _ = multiply(a, b, scheme, 1, swap=True)
    x, y = blocks(a)[0], blocks(b)[1]
    return dict(A=a, B=b, XY=direct(x, y), YX=direct(y, x),
                products=products, correct=correct, swapped=incorrect)


def generate():
    scheme = dict(left=LEFT, right=RIGHT, output=OUTPUT)
    products, words = expand(LEFT, RIGHT, OUTPUT)
    _, swapped = expand(LEFT, RIGHT, OUTPUT, swap=True)
    return dict(scheme=scheme, products=products, words=words, swapped_words=swapped,
                witness=example(scheme),
                levels=[dict(k=k, fast=7**k, direct=8**k, gain=Fraction(8, 7)**k,
                             saving=1 - Fraction(7, 8)**k) for k in range(5)])


def verify(cert):
    s = cert["scheme"]
    for key, rows, cols in (("left", 7, 4), ("right", 7, 4), ("output", 4, 7)):
        require(len(s[key]) == rows and all(len(row) == cols for row in s[key]),
                "wrong number of linear forms or coefficients")
        require(all(type(x) is int and -1 <= x <= 1 for row in s[key] for x in row),
                "non-integral or unexpected Strassen coefficient")
    products, words = expand(**s)
    target = [{"ae": 1, "bg": 1}, {"af": 1, "bh": 1},
              {"ce": 1, "dg": 1}, {"cf": 1, "dh": 1}]
    require(products == cert["products"] and all(products), "invalid product expansion")
    require(words == target == cert["words"], "ordered coefficient mismatch")

    changed, swapped = expand(**s, swap=True)
    require(changed[2] == {"fa": 1, "ah": -1}, "wrong term reversed")
    require(swapped == cert["swapped_words"] and swapped != target, "missing swap")
    for poly, expected in zip(swapped, target):
        commutative = collect(("".join(sorted(word)), w) for word, w in poly.items())
        require(commutative == expected, "swap visible to scalar multiplication")

    w = cert["witness"]
    for m in [w["A"], w["B"]]:
        require(len(m) == 4 and all(len(row) == 4 for row in m), "bad block dimensions")
    a, b = w["A"], w["B"]
    x, y = blocks(a)[0], blocks(b)[1]
    require(direct(x, y) == w["XY"] != w["YX"] == direct(y, x), "commuting blocks")
    result, count, parts = multiply(a, b, s, 1)
    require(parts == w["products"] and count == 56, "bad seven-product trace")
    require(result == w["correct"] == direct(a, b), "wrong block product")
    wrong, _, _ = multiply(a, b, s, 1, swap=True)
    delta = linear([1, -1], [w["YX"], w["XY"]])
    zero = [[0, 0], [0, 0]]
    require(wrong == w["swapped"] != result and
            blocks(linear([1, -1], [wrong, result])) == [zero, delta, zero, delta],
            "block commutator does not explain the difference")

    require(len(cert["levels"]) == 5, "missing recursion levels")
    fast = ordinary = 1
    for k, level in enumerate(cert["levels"]):
        require(level == dict(k=k, fast=fast, direct=ordinary,
                              gain=Fraction(ordinary, fast),
                              saving=Fraction(ordinary-fast, ordinary)),
                "wrong recursive work")
        n = 1 << k
        a = [[(11*i + 7*j) % 23 - 10 for j in range(n)] for i in range(n)]
        b = [[(i*j + 3*j + 5*i) % 17 - 8 for j in range(n)] for i in range(n)]
        actual, leaves, _ = multiply(a, b, s, k)
        require(actual == direct(a, b) and leaves == fast and n**3 == ordinary,
                "recursion or leaf count failed")
        fast *= 7
        ordinary *= 8
