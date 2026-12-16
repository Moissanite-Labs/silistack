"""Inject one source edit at a time and require a proof failure or C disagreement.

Only the named local modules and literal substitutions below are compiled.
A missing site, syntax error, import failure or unexpected exception fails the
suite. No working tree file is changed.
"""

from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certs import fixed, kronecker, momentum, polar, rounding, sign
from certs.stream import DATA, NATIVE, encode


EDITS = {
    polar: (
        ("Q(3, 2), Q(-1", "Q(5, 2), Q(-1"),
        ("Q(-1, 2))", "Q(1, 2))"),
        ("Q(15, 8)", "Q(13, 8)"),
        ("Q(-5, 4)", "Q(-5, 8)"),
        ("Q(3, 8)", "Q(-3, 8)"),
        ("6889, 2000", "6888, 2000"),
        ("-191, 40", "-190, 40"),
        ("4063, 2000", "4064, 2000"),
        ("s * (a +", "s * (a -"),
        ("b + c*s*s", "b - c*s*s"),
        ("a*u + b*v", "a*u - b*v"),
        ("b*v + c*w", "b*v - c*w"),
        ("matmul(cube, gram)", "matmul(x, gram)"),
        ("e**2 * (4", "e**3 * (4"),
        ("4 - s*s", "4 + s*s"),
        ("Q(7, 4)", "Q(8, 4)"),
        ("Q(5, 2)", "Q(4, 2)"),
        ("(start**2 - 3)", "(start**2 + 3)"),
        ("Q(i, 4), Q(j, 4)", "Q(j, 4), Q(i, 4)"),
        ("Q(-4, 5)", "Q(4, 5)"),
    ),
    rounding: (
        ("4330127", "4330128"),
        ("Q(1, 65536)", "Q(1, 64)"),
        ("exponent -= 1", "exponent += 1"),
        ("exponent + 1 - precision", "exponent + 2 - precision"),
        ("round(x / unit)", "int(x / unit)"),
        ("fl(3 - fl(s*s))", "fl(3 - s*s)"),
        ("fl(s*s)", "fl(s)"),
        ("fl(s*s)) / 2", "fl(s*s)) / 4"),
        ("range(60)", "range(15)"),
        ("step(x), step(y)\n", "step(x), step(x)\n"),
        ("fl(Q(3, 5))", "fl(Q(4, 5))"),
        ("fl(Q(4, 5))", "fl(Q(3, 5))"),
        ("a*a + b*b", "a*a - b*b"),
        ("max(abs(x*x-1)", "min(abs(x*x-1)"),
        ("max(abs(x-1)", "min(abs(x-1)"),
        ("precision + 1", "precision + 2"),
        ("1 + delta", "1 + 2*delta"),
        ("stored[1][1] - 1", "stored[1][1] + 1"),
        ("delta / det", "det / delta"),
        ("1-ratio", "ratio-1"),
    ),
    kronecker: (
        ("a * b for a", "a + b for a"),
        ("for u in x for v in y", "for v in y for u in x"),
        ("for col in transpose(rows)", "for col in matrix(rows)"),
        ("lower[j][k] * pivots[k]", "lower[j][k] + pivots[k]"),
        ("a[j][j] - sum", "a[j][j] + sum"),
        ("a[i][j] - sum", "a[i][j] + sum"),
        ("residual / pivot", "residual * pivot"),
        ("x[i] -= sum", "x[i] += sum"),
        ("x[i] / pivots[i] - sum", "x[i] / pivots[i] + sum"),
        ("x[i] / pivots[i]", "x[i] * pivots[i]"),
        ("kron(inverse(left), inverse(right))", "kron(inverse(right), inverse(left))"),
        ("matmul(right, gradient)", "matmul(gradient, right)"),
        ("accumulate(pivots, mul)", "accumulate(pivots)"),
        ("(p, q, q, p)", "(p, q, p, q)"),
        ("p + q, p - q", "p + q, p + q"),
        ("s1 / 2, s2 / 2", "s1 / 2, s2 / 3"),
        ("s1 / 2, s1 / 2", "s1 / 3, s1 / 3"),
        ("(norm + s2)", "(norm - s2)"),
        ("(norm - s2)", "(norm + s2)"),
        ("max(ratios) / min(ratios)", "min(ratios) / max(ratios)"),
    ),
    momentum: (
        ("m / upper", "upper / m"),
        ("upper - m", "upper + m"),
        ("2 / (upper + m)", "1 / (upper + m)"),
        ("4 / (upper", "3 / (upper"),
        ("hb**2, hb", "hb, hb"),
        ("1 + result.hb_beta", "1 - result.hb_beta"),
        ("2 * sign * hb", "sign * hb"),
        ("1 - alpha * upper", "1 + alpha * upper"),
        ("(x + t*z)", "(x - t*z)"),
        ("xn = y - g", "xn = y + g"),
        ("rho*z + t*", "rho*z - t*"),
        ("g / m)", "g / upper)"),
        ("- g*(x-y)", "+ g*(x-y)"),
        ("-fy + g*y", "-fy - g*y"),
        ("- g**2 / (2*upper)", "+ g**2 / (2*upper)"),
        ("rho / (1+t)", "rho / (2+t)"),
        ("m*rho*t /", "m*rho*t*t /"),
        ("(1, 24, -12)", "(1, 23, -12)"),
        ("(25, -24, 36)", "(25, -24, 35)"),
        ("(792, -2208, 2592)", "(793, -2208, 2592)"),
        ("x-cycle[i-1]", "x+cycle[i-1]"),
        ("Q(33, 10)", "Q(30, 10)"),
    ),
    sign: (
        ("a*b for a, b in zip(h, x)", "a+b for a, b in zip(h, x)"),
        ("beta*a + (1-beta)*b", "beta*a - (1-beta)*b"),
        ("mix(beta1)", "mix(beta2)"),
        ("mix(beta2)", "mix(beta1)"),
        ("(b > 0)", "(b >= 0)"),
        ("(b < 0)", "(b <= 0)"),
        ("a - eta*d", "a + eta*d"),
        ("abs(g) - g*d", "abs(g) + g*d"),
        ("norm-error", "norm+error"),
        ("upper*eta**2", "min(h)*eta**2"),
        ("eta**2*sum(d*d", "eta**2*sum(d"),
        ("a*b*b for a", "a*b for a"),
        ("value(x) - value(updated)", "value(updated) - value(x)"),
        ("(upper-a)", "(upper+a)"),
        ("(1, 2, 4)", "(1, 2, 5)"),
        ("Q(1, 8)", "Q(1, 4)"),
        ("Q(b, 4)", "Q(b, 5)"),
        ("Q(7, 8)", "Q(6, 8)"),
        ("8*r for r", "4*r for r"),
        ("128*step.gain", "64*step.gain"),
    ),
    fixed: (
        ("SCALE = 1024", "SCALE = 512"),
        ("2 * r >= denominator", "2 * r > denominator"),
        ("2 * r >= denominator", "r >= denominator"),
        ("return -magnitude", "return magnitude"),
        ("3 * SCALE**2 * s - s**3", "3 * SCALE**2 * s + s**3"),
        ("s**3, 2 * SCALE**2", "s**3, 3 * SCALE**2"),
        ("s**3, 2 *", "s**2, 2 *"),
        ("map(mul, column, v)", "map(mul, column, column)"),
        ("map(mul, row, column)", "map(mul, row, row)"),
        ("3 * SCALE**2 * s - cubic", "3 * SCALE**2 * s + cubic"),
        ("cubic, 2 * SCALE**2", "cubic, 3 * SCALE**2"),
        ("difference = a - b", "difference = b - a"),
        ("SCALE * b + b1", "SCALE * a + b1"),
        ("b1 * difference", "b2 * difference"),
        ("direction < 0", "direction <= 0"),
        ("direction > 0", "direction >= 0"),
        ("-eta if direction", "eta if direction"),
        ("SCALE * b + b2", "SCALE * a + b2"),
        ("b2 * difference", "b1 * difference"),
        ("difference, SCALE)", "difference, 2*SCALE)"),
    ),
}


def fixed_cases():
    yield "spectral", ([-16385, -2048, -513, -1, 0, 1, 513, 7001],)
    yield "matrix", (2, 3, [1024, 713, -912, 31, 0, -109])
    yield "lion", ([5, 0, -6, 1], [-1, 0, 512, 1], [0, 0, -3, 0], 9, 1, 512)


def native_fixed():
    library = fixed.load_library()
    results = []
    for name, args in fixed_cases():
        call = fixed.prepare(library, 0, name, *args)
        call()
        results.append(call.result())
    return results


def run(module, namespace):
    if module is fixed:
        return [namespace[name](*args) for name, args in fixed_cases()]
    return encode(namespace["records"]())


def main():
    native = subprocess.check_output([NATIVE, "--emit"])
    if DATA.read_bytes() != native:
        raise ArithmeticError("native fixture mismatch")
    count = rejected = 0
    for module, edits in EDITS.items():
        if module is fixed:
            expected = native_fixed()
        else:
            kinds = {row[0] for row in module.records()}
            expected = b"".join(row for row in native.splitlines(keepends=True)
                                if int(row.split()[0]) in kinds)
        if run(module, vars(module)) != expected:
            raise ArithmeticError("baseline failed")
        source = Path(module.__file__).read_text(encoding="utf-8")
        changed = set()
        for before, after in edits:
            if source.count(before) != 1:
                raise ValueError(f"ambiguous mutation site in {module.__name__} {before!r}")
            mutant = source.replace(before, after)
            if mutant == source or mutant in changed:
                raise ValueError("duplicate or empty mutation")
            changed.add(mutant)
            namespace = {name: vars(module)[name] for name in ("__name__", "__package__", "__file__")}
            exec(compile(mutant, module.__file__, "exec"), namespace)
            try:
                result = run(module, namespace)
            except (ValueError, ArithmeticError) as exc:
                # A broken proof or invalid factor counts. Crashes never count.
                if type(exc) is ValueError:
                    if not str(exc).startswith(("nonpositive pivot", "factors must have")):
                        raise
                elif type(exc) is not ArithmeticError:
                    raise
                rejected += 1
            else:
                if result == expected:
                    raise ArithmeticError(f"survived in {module.__name__} {before!r} to {after!r}")
            count += 1
        print(f"{module.__name__} killed {len(edits)}/{len(edits)}")
    if count < 100:
        raise ArithmeticError("insufficient mutation coverage")
    print(f"Source mutations killed {count}/{count} "
          f"({rejected} proof or input failures, {count-rejected} C disagreements)")


if __name__ == "__main__":
    main()
