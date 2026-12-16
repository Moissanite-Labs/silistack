"""Exact scalar DAGs, two AD modes and an interpolation cross-check."""

from dataclasses import dataclass
from fractions import Fraction as Q


def _exact(value):
    if type(value) not in (int, Q):
        raise TypeError("expected int or Fraction")
    return Q(value)


def _vector(values, size):
    result = tuple(map(_exact, values))
    if len(result) != size:
        raise ValueError(f"expected {size} coordinates")
    return result


@dataclass(frozen=True, slots=True)
class Graph:
    """Inputs occupy indices 0 through arity-1, followed by nodes in order."""

    arity: int
    nodes: tuple
    outputs: tuple[int, ...]

    def __post_init__(self):
        if type(self.arity) is not int or self.arity < 1:
            raise ValueError("invalid input count")
        if type(self.nodes) is not tuple or type(self.outputs) is not tuple:
            raise TypeError("nodes and outputs must be tuples")
        for i, node in enumerate(self.nodes, self.arity):
            if type(node) is not tuple or not node or type(node[0]) is not str:
                raise ValueError("invalid node")
            if node[0] == "const" and len(node) == 2:
                _exact(node[1])
            elif node[0] in ("add", "mul", "div") and len(node) == 3:
                if any(type(j) is not int or not 0 <= j < i for j in node[1:]):
                    raise ValueError("invalid operand or forward reference")
            else:
                raise ValueError("invalid operation or arity")
        size = self.arity + len(self.nodes)
        if not self.outputs or any(type(j) is not int or not 0 <= j < size
                                   for j in self.outputs):
            raise ValueError("invalid outputs")


@dataclass(frozen=True, slots=True)
class Dual:
    value: Q
    tangent: Q

    def __post_init__(self):
        object.__setattr__(self, "value", _exact(self.value))
        object.__setattr__(self, "tangent", _exact(self.tangent))

    def __add__(self, other):
        return Dual(self.value + other.value, self.tangent + other.tangent)

    def __mul__(self, other):
        return Dual(self.value * other.value,
                    self.value * other.tangent + self.tangent * other.value)

    def __truediv__(self, other):
        quotient = self.value / other.value
        return Dual(quotient, (self.tangent - quotient * other.tangent) / other.value)


def _evaluate(graph, inputs, constant):
    tape = list(inputs)
    for op, *args in graph.nodes:
        if op == "const":
            value = constant(_exact(args[0]))
        else:
            a, b = (tape[j] for j in args)
            if op == "add":
                value = a + b
            elif op == "mul":
                value = a * b
            else:
                value = a / b
        tape.append(value)
    return tuple(tape)


def primal(graph, x):
    """Return all primal activations in node order, including inputs."""
    return _evaluate(graph, _vector(x, graph.arity), Q)


def jvp(graph, x, u):
    """Return (f(x), J(x) u) by arithmetic in Q[e]/(e²)."""
    duals = map(Dual, _vector(x, graph.arity), _vector(u, graph.arity))
    tape = _evaluate(graph, duals, lambda c: Dual(c, Q(0)))
    return (tuple(tape[i].value for i in graph.outputs),
            tuple(tape[i].tangent for i in graph.outputs))


def _pullback(graph, tape, v):
    adj = [Q(0)] * len(tape)
    for i, seed in zip(graph.outputs, _vector(v, len(graph.outputs)), strict=True):
        adj[i] += seed
    for i in range(len(tape) - 1, graph.arity - 1, -1):
        node = graph.nodes[i - graph.arity]
        if node[0] == "const":
            continue
        op, a, b = node
        if op == "add":
            adj[a] += adj[i]
            adj[b] += adj[i]
        elif op == "mul":
            adj[a] += adj[i] * tape[b]
            adj[b] += adj[i] * tape[a]
        else:
            adj[a] += adj[i] / tape[b]
            adj[b] -= adj[i] * tape[a] / (tape[b] * tape[b])
    return tuple(adj[:graph.arity])


def vjp(graph, x, v):
    """Return J(x)^T v, accumulating all edges and repeated outputs."""
    return _pullback(graph, primal(graph, x), v)


def _degree_bound(graph):
    # Bound numerator and denominator degrees separately along any input axis.
    degrees = [(1, 0)] * graph.arity
    for op, *args in graph.nodes:
        if op == "const":
            degrees.append((0, 0))
            continue
        (a, b), (c, d) = (degrees[j] for j in args)
        if op == "add":
            degrees.append((max(a + d, b + c), b + d))
        elif op == "mul":
            degrees.append((a + c, b + d))
        else:
            degrees.append((a + d, b + c))
    return max(max(degrees[i]) for i in graph.outputs)


def _projective(graph, x, axis, t):
    # Keep unreduced polynomials P(t), D(t) even at a pole away from t=0.
    pairs = [(z + (t if i == axis else 0), Q(1)) for i, z in enumerate(x)]
    for op, *args in graph.nodes:
        if op == "const":
            pairs.append((Q(args[0]), Q(1)))
            continue
        (a, b), (c, d) = (pairs[j] for j in args)
        if op == "add":
            pairs.append((a * d + b * c, b * d))
        elif op == "mul":
            pairs.append((a * c, b * d))
        else:
            pairs.append((a * d, b * c))
    return tuple(pairs[j] for j in graph.outputs)


def _linear_term(samples):
    """Extract [t]P from P(0),...,P(d) using Newton's finite differences."""
    result = Q(0)
    for k in range(1, len(samples)):
        samples = [b - a for a, b in zip(samples, samples[1:])]
        result += (-1) ** (k + 1) * samples[0] / k
    return result


def jacobian(graph, x):
    """Reference for small-degree DAGs, independent of both AD sweeps."""
    x = _vector(x, graph.arity)
    primal(graph, x)  # Reject undefined intermediate operations at the base point.
    degree = _degree_bound(graph)
    rows = [[] for _ in graph.outputs]
    for axis in range(graph.arity):
        samples = [_projective(graph, x, axis, t) for t in range(degree + 1)]
        for row, pairs in zip(rows, zip(*samples, strict=True), strict=True):
            p, d = zip(*pairs, strict=True)
            row.append((_linear_term(p) * d[0] - p[0] * _linear_term(d)) / d[0] ** 2)
    return tuple(map(tuple, rows))


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), Q(0))


def _strings(vector):
    return list(map(str, vector))


def certify(graph, x, u, v):
    """Check both products against a materialized Jacobian, then check duality."""
    x = _vector(x, graph.arity)
    u = _vector(u, graph.arity)
    v = _vector(v, len(graph.outputs))
    values, forward = jvp(graph, x, u)
    reverse = vjp(graph, x, v)
    if values != tuple(p / d for p, d in _projective(graph, x, 0, 0)):
        raise ArithmeticError("primal disagrees with projective evaluation")
    matrix = jacobian(graph, x)
    if forward != tuple(_dot(row, u) for row in matrix):
        raise ArithmeticError("JVP disagrees with interpolation")
    if reverse != tuple(_dot(col, v) for col in zip(*matrix, strict=True)):
        raise ArithmeticError("VJP disagrees with interpolation")
    lhs, rhs = _dot(v, forward), _dot(reverse, u)
    if lhs != rhs:
        raise ArithmeticError("adjoint mismatch")
    return {"x": _strings(x), "u": _strings(u), "v": _strings(v),
            "value": _strings(values), "jvp": _strings(forward),
            "vjp": _strings(reverse), "lhs": str(lhs), "rhs": str(rhs),
            "residual": str(lhs - rhs)}


def families():
    """Five example maps Q³ -> Q², including h[k+1] = w h[k] + b."""
    recurrent = []
    state = 0
    for _ in range(8):
        recurrent.extend((("mul", state, 1), ("add", 3 + len(recurrent), 2)))
        state = 2 + len(recurrent)
    return {
        "polynomial": Graph(3, (
            ("mul", 0, 0), ("mul", 1, 1), ("mul", 3, 0), ("add", 3, 4),
            ("mul", 4, 2), ("add", 5, 7), ("add", 6, 2)), (8, 9)),
        "bilinear": Graph(3, (
            ("mul", 0, 1), ("mul", 0, 2), ("add", 3, 4)), (3, 5)),
        "residual": Graph(3, (
            ("mul", 0, 1), ("add", 3, 2), ("mul", 4, 4), ("add", 0, 5),
            ("mul", 2, 4), ("add", 1, 7)), (6, 8)),
        "rational": Graph(3, (
            ("const", 1), ("mul", 0, 0), ("mul", 1, 1), ("add", 3, 5),
            ("add", 4, 6), ("div", 0, 7), ("add", 2, 1), ("div", 9, 6)), (8, 10)),
        "recurrent": Graph(3, tuple(recurrent), (10, 18)),
    }


# Inputs (w, b, x, y) with w and b shared across examples.
SQUARED_ERROR = Graph(4, (
    ("mul", 0, 2), ("add", 4, 1), ("const", -1), ("mul", 6, 3),
    ("add", 5, 7), ("mul", 8, 8), ("const", Q(1, 2)), ("mul", 9, 10),
), (11,))


def batch_gradient(params, samples, loss=SQUARED_ERROR):
    """Copy a scalar loss per example, tying the leading parameter inputs."""
    params = tuple(map(_exact, params))
    shared = len(params)
    if not 1 <= shared <= loss.arity or len(loss.outputs) != 1:
        raise ValueError("a scalar loss with shared parameters is required")
    nodes, losses = [], []
    for sample in samples:
        indices = list(range(shared))
        for value in _vector(sample, loss.arity - shared):
            indices.append(shared + len(nodes))
            nodes.append(("const", value))
        for op, *args in loss.nodes:
            local = (op, args[0]) if op == "const" else (op, indices[args[0]], indices[args[1]])
            indices.append(shared + len(nodes))
            nodes.append(local)
        losses.append(indices[loss.outputs[0]])
    n = len(losses)
    if not n:
        raise ValueError("empty batch")
    graph = Graph(shared, tuple(nodes), tuple(losses))
    tape = primal(graph, params)
    return (_pullback(graph, tape, (1,) * n),
            _pullback(graph, tape, (Q(1, n),) * n))


def accumulate(params, samples, groups, loss=SQUARED_ERROR):
    """Combine disjoint micro-batches of arbitrary order, preserving both reductions."""
    params = tuple(map(_exact, params))
    samples = tuple(samples)
    groups = tuple(map(tuple, groups))
    indices = [i for group in groups for i in group]
    n = len(samples)
    if (not n or not all(groups) or any(type(i) is not int for i in indices)
            or sorted(indices) != list(range(n))):
        raise ValueError("expected a partition into nonempty groups")
    total, mean = [Q(0) for _ in params], [Q(0) for _ in params]
    for group in groups:
        sums, means = batch_gradient(params, (samples[i] for i in group), loss)
        for j in range(len(params)):
            total[j] += sums[j]
            mean[j] += Q(len(group), n) * means[j]
    return tuple(total), tuple(mean)


def _batch_records():
    params = (Q(2, 3), Q(-1, 2))
    samples = tuple((i, i * i - 1) for i in range(-3, 4))
    n = len(samples)
    full = batch_gradient(params, samples)
    for mask in range(1 << (n - 1)):
        cuts = [0] + [j for j in range(1, n) if mask & (1 << (j - 1))] + [n]
        groups = [range(i, j) for i, j in zip(cuts, cuts[1:])]
        actual = accumulate(params, samples, groups)
        if actual != full:
            raise ArithmeticError("micro-batch reduction mismatch")
        yield {"kind": "batch", "id": str(mask), "sizes": list(map(len, groups)),
               "sum": _strings(actual[0]), "mean": _strings(actual[1]),
               "residual": str(max(abs(a - b) for x, y in zip(actual, full)
                                   for a, b in zip(x, y)))}
    a, b = (batch_gradient(params, group)[1] for group in (samples[:1], samples[1:]))
    wrong = tuple((x + y) / 2 for x, y in zip(a, b, strict=True))
    if wrong == full[1]:
        raise ArithmeticError("missing normalization witness")
    yield {"kind": "normalization", "id": "unequal", "sizes": [1, n - 1],
           "correct": _strings(full[1]), "wrong": _strings(wrong)}


def stale_witness():
    """Overwrite the saved square for f(x) = (x²)² after the primal pass."""
    graph = Graph(1, (("mul", 0, 0), ("mul", 1, 1)), (2,))
    tape = list(primal(graph, (2,)))
    _, forward = jvp(graph, (2,), (1,))
    tape[1] += 1
    reverse = _pullback(graph, tape, (1,))
    if forward == reverse:
        raise ArithmeticError("missing overwrite witness")
    return {"kind": "stale", "id": "square", "lhs": str(forward[0]),
            "rhs": str(reverse[0]), "residual": str(forward[0] - reverse[0])}


def records():
    for name, graph in families().items():
        for i in range(16):
            x = tuple(Q((7 * i + 5 * j) % 17 - 8, (i + j) % 4 + 2) for j in range(3))
            u = tuple(Q((5 * i + j) % 13 - 6, j + 2) for j in range(3))
            v = (Q(2 * i - 7, 3), Q(9 - i, 4))
            if i == 0:
                u = (0, 0, 0)
            if i == 1:
                v = (0, 0)
            yield {"kind": "duality", "id": f"{name}-{i}", **certify(graph, x, u, v)}
    yield from _batch_records()
    yield stale_witness()


if __name__ == "__main__":
    print(f"exact AD records: {sum(1 for _ in records())}")
