#include "rat.h"

enum { LIMIT = 32 };

static Rat square(Rat x) {
    return mul(x, x);
}

static Rat inner(const Rat *x, const Rat *y, size_t len, size_t stride) {
    Rat result = ZERO;
    for (size_t i = 0; i < len; ++i)
        result = add(result, mul(x[i * stride], y[i * stride]));
    return result;
}

static bool orthonormal(const Rat *a, size_t rows, size_t cols) {
    for (size_t i = 0; i < cols; ++i)
        for (size_t j = 0; j <= i; ++j)
            if (!eq(inner(a + i, a + j, rows, cols), i == j ? ONE : ZERO))
                return false;
    return true;
}

/* Lagrange's identity decomposes the slack into squared two-column minors. */
static Rat minors(const Rat *q, const Rat *e, size_t n) {
    Rat result = ZERO;
    for (size_t j = 0; j < n; ++j)
        for (size_t k = 0; k < j; ++k)
            result = add(result, square(sub(mul(q[j], e[k]), mul(q[k], e[j]))));
    return result;
}

/* Row-major K, U, V, sigma, queries, right Gram spectrum, K_r, total,
 * tail, capture, then three query-by-token tables of squared logit
 * changes, upper bounds and slack. Count is in Rat elements. */
int check_spectrum(size_t m, size_t n, size_t s, size_t r, size_t nq,
                   const Rat *data, size_t count) {
    if (!data || !m || !n || !s || !nq || m > LIMIT || n > LIMIT || nq > LIMIT
            || s > m || s > n || r > s) return 0;
    if (count != 2*m*n + (m+n+1)*s + nq*n + n + 3 + 3*nq*m) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!eq(data[i], rat(data[i].n, data[i].d))) return 0;

    const Rat *k = data;
    const Rat *u = k + m*n;
    const Rat *v = u + m*s;
    const Rat *sigma = v + n*s;
    const Rat *queries = sigma + s;
    const Rat *gram = queries + nq*n;
    const Rat *truncated = gram + n;
    const Rat *energy = truncated + m*n;
    const Rat *changes = energy + 3;
    const Rat *bounds = changes + nq*m;
    const Rat *slack = bounds + nq*m;

    if (!orthonormal(u, m, s) || !orthonormal(v, n, s)) return 0;
    Rat total = ZERO, tail = ZERO;
    for (size_t j = 0; j < n; ++j) {
        if (j < s) {
            if (sigma[j].n < 0 || !eq(gram[j], square(sigma[j]))) return 0;
            if (j > 0) {
                Rat difference = sub(sigma[j-1], sigma[j]);
                if (!valid_rat(difference) || difference.n < 0) return 0;
            }
        } else if (!eq(gram[j], ZERO)) return 0;
        total = add(total, gram[j]);
        if (j >= r) tail = add(tail, gram[j]);

        /* Check K^T K = V diag(gram) V^T directly, including the null space. */
        for (size_t i = 0; i <= j; ++i) {
            Rat entry = ZERO;
            for (size_t a = 0; a < s; ++a)
                entry = add(entry, mul(gram[a], mul(v[i*s+a], v[j*s+a])));
            if (!eq(entry, inner(k + i, k + j, m, n))) return 0;
        }
    }
    if (total.n <= 0 || !eq(total, energy[0]) || !eq(tail, energy[1])
            || !eq(mul(energy[2], total), sub(total, tail))) return 0;

    Rat residual_energy = ZERO;
    for (size_t i = 0; i < m; ++i) {
        Rat e[LIMIT];
        for (size_t j = 0; j < n; ++j) {
            Rat kept = ZERO, dropped = ZERO;
            for (size_t a = 0; a < s; ++a) {
                Rat term = mul(sigma[a], mul(u[i*s+a], v[j*s+a]));
                if (a < r) kept = add(kept, term);
                else dropped = add(dropped, term);
            }
            if (!eq(kept, truncated[i*n+j]) || !eq(add(kept, dropped), k[i*n+j]))
                return 0;
            e[j] = dropped;
        }
        Rat norm = inner(e, e, n, 1);
        residual_energy = add(residual_energy, norm);
        for (size_t b = 0; b < nq; ++b) {
            const Rat *q = queries + b*n;
            size_t at = b*m + i;
            Rat lhs = square(inner(q, e, n, 1));
            Rat rhs = mul(inner(q, q, n, 1), norm);
            if (!eq(changes[at], lhs) || !eq(bounds[at], rhs)
                    || !eq(slack[at], sub(rhs, lhs)) || !eq(slack[at], minors(q, e, n)))
                return 0;
        }
    }
    return eq(residual_energy, tail);
}
