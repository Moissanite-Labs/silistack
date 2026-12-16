#include "cert.h"
#include <stdbool.h>

/* Checked rational arithmetic. An invalid denominator propagates failure.
 * Keeping magnitudes at most INT64_MAX also makes negation safe. */
typedef om_ratio Rat;
static const Rat invalid = {0, 0}, zero = {0, 1}, one = {1, 1};

static bool valid(Rat a) { return a.den > 0 && a.num != INT64_MIN; }
static int64_t mag(int64_t x) { return x < 0 ? -x : x; }

static int64_t gcd(int64_t a, int64_t b) {
    while (b) {
        int64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

static Rat reduced(Rat a) {
    if (!valid(a)) return invalid;
    int64_t g = gcd(mag(a.num), a.den);
    return (Rat){a.num / g, a.den / g};
}

static bool equal(Rat a, Rat b) {
    a = reduced(a);
    b = reduced(b);
    return valid(a) && a.num == b.num && a.den == b.den;
}

static Rat neg(Rat a) {
    return valid(a) ? (Rat){-a.num, a.den} : invalid;
}

static bool fits(int64_t a, int64_t b) {
    return b == 0 || mag(a) <= INT64_MAX / mag(b);
}

static Rat times(Rat a, Rat b) {
    if (!valid(a) || !valid(b)) return invalid;
    int64_t g = gcd(mag(a.num), b.den), h = gcd(mag(b.num), a.den);
    a.num /= g;
    b.den /= g;
    b.num /= h;
    a.den /= h;
    if (!fits(a.num, b.num) || !fits(a.den, b.den)) return invalid;
    return reduced((Rat){a.num * b.num, a.den * b.den});
}

static Rat plus(Rat a, Rat b) {
    if (!valid(a) || !valid(b)) return invalid;
    int64_t g = gcd(a.den, b.den), k = b.den / g, l = a.den / g;
    if (!fits(a.num, k) || !fits(b.num, l) || !fits(a.den, k)) return invalid;
    int64_t x = a.num * k, y = b.num * l;
    if ((y > 0 && x > INT64_MAX - y) || (y < 0 && x < -INT64_MAX - y))
        return invalid;
    return reduced((Rat){x + y, a.den * k});
}

enum { LIMIT = 6 };
typedef struct { Rat e[LIMIT][LIMIT]; } Mat;

static Mat read_matrix(size_t rows, size_t cols, const Rat *data) {
    Mat m = {0};
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            m.e[i][j] = reduced(data[i * cols + j]);
    return m;
}

static Rat entry(size_t n, const Mat *a, const Mat *b, size_t i, size_t j,
                 bool transpose_a) {
    Rat sum = zero;
    for (size_t k = 0; k < n; ++k) {
        Rat x = transpose_a ? a->e[k][i] : a->e[i][k];
        sum = plus(sum, times(x, b->e[k][j]));
    }
    return sum;
}

/* Laplace expansion along the first selected row. Equal row and column
 * masks select a principal minor. */
static Rat minor_det(const Mat *m, unsigned rows, unsigned cols) {
    if (!rows) return one;
    unsigned i = 0;
    while (!(rows & (1u << i))) ++i;
    Rat sum = zero;
    bool minus = false;
    for (unsigned j = 0; j < LIMIT; ++j) {
        if (!(cols & (1u << j))) continue;
        Rat x = m->e[i][j];
        if (!valid(x)) return invalid;
        if (x.num) {
            Rat d = minor_det(m, rows ^ (1u << i), cols ^ (1u << j));
            sum = plus(sum, times(minus ? neg(x) : x, d));
        }
        minus = !minus;
    }
    return sum;
}

static bool orthogonal(size_t n, const Mat *q) {
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            if (!equal(entry(n, q, q, i, j, true), i == j ? one : zero)) return false;
    return true;
}

/* Check Q + QA = I - A directly, without inverting a matrix. */
static bool cayley(size_t n, const Mat *a, const Mat *q) {
    unsigned mask = (1u << n) - 1;
    if (!orthogonal(n, q) || !equal(minor_det(q, mask, mask), one)) return false;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            Rat x = a->e[i][j];
            if (!equal(x, neg(a->e[j][i]))) return false;
            Rat lhs = plus(q->e[i][j], entry(n, q, a, i, j, false));
            if (!equal(lhs, plus(i == j ? one : zero, neg(x)))) return false;
        }
    return true;
}

int om_group(size_t n, size_t p, const Rat *a, const Rat *q, const Rat *x,
             const Rat *w, const Rat *qw, const Rat *gram, Rat norm2) {
    if (!n || n > LIMIT || !p || p > LIMIT || !a || !q || !x || !w || !qw || !gram)
        return 0;
    Mat A = read_matrix(n, n, a), Q = read_matrix(n, n, q);
    if (!cayley(n, &A, &Q)) return 0;
    Mat X = read_matrix(n, 1, x), W = read_matrix(n, p, w), Y = read_matrix(n, p, qw);
    Rat norm = zero;
    for (size_t i = 0; i < n; ++i) {
        Rat y = entry(n, &Q, &X, i, 0, false);
        norm = plus(norm, times(y, y));
        for (size_t j = 0; j < p; ++j)
            if (!equal(Y.e[i][j], entry(n, &Q, &W, i, j, false))) return 0;
    }
    if (!equal(norm, norm2) || !equal(norm, entry(n, &X, &X, 0, 0, true))) return 0;
    for (size_t i = 0; i < p; ++i)
        for (size_t j = 0; j < p; ++j) {
            Rat g = gram[i * p + j];
            if (!equal(g, entry(n, &W, &W, i, j, true)) ||
                !equal(g, entry(n, &Y, &Y, i, j, true))) return 0;
        }
    return 1;
}

int om_pair(size_t n, const Rat *a, const Rat *b, const Rat *q,
            const Rat *r, const Rat *avg, const Rat *defect, Rat gap2) {
    if (!n || n > LIMIT || !a || !b || !q || !r || !avg || !defect) return 0;
    Mat A = read_matrix(n, n, a), B = read_matrix(n, n, b);
    Mat Q = read_matrix(n, n, q), R = read_matrix(n, n, r);
    Mat C = read_matrix(n, n, avg), middle = {0};
    if (!cayley(n, &A, &Q) || !cayley(n, &B, &R)) return 0;
    Rat gap = zero;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            middle.e[i][j] = times((Rat){1, 2}, plus(A.e[i][j], B.e[i][j]));
            Rat qr = entry(n, &Q, &R, i, j, false);
            Rat rq = entry(n, &R, &Q, i, j, false);
            if (!equal(plus(qr, neg(rq)), defect[i * n + j])) return 0;
            Rat delta = plus(C.e[i][j], neg(qr));
            gap = plus(gap, times(delta, delta));
        }
    return equal(gap, gap2) && cayley(n, &middle, &C);
}

int om_polar(size_t n, const Rat *m, const Rat *u, const Rat *s, const Rat *better) {
    if (!n || n > LIMIT || !m || !u || !s) return 0;
    Mat M = read_matrix(n, n, m), U = read_matrix(n, n, u), S = read_matrix(n, n, s);
    if (!orthogonal(n, &U)) return 0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            if (!equal(S.e[i][j], entry(n, &U, &M, i, j, true))) return 0;
            if (!better && !equal(S.e[i][j], S.e[j][i])) return 0;
        }
    if (better) {
        Mat V = read_matrix(n, n, better);
        if (!orthogonal(n, &V)) return 0;
        Rat gain = zero;
        for (size_t i = 0; i < n; ++i)
            gain = plus(gain, plus(entry(n, &V, &M, i, i, true), neg(S.e[i][i])));
        return valid(gain) && gain.num > 0;
    }
    for (unsigned mask = 1; mask < (1u << n); ++mask) {
        Rat d = minor_det(&S, mask, mask);
        if (!valid(d) || d.num < 0) return 0;
    }
    return 1;
}
