#include "rotary.h"

/*
 * The rotations and all vector identities below are integer identities after
 * clearing denominators. Each residue computation uses 0 <= x < p < 2^31.
 * A two-term dot product thus fits in 63 bits before reduction. No division
 * in a finite field is needed. See rotary_verify for the uniqueness bound.
 */
typedef uint64_t Word;
typedef struct { Word x, y; } Pair;
typedef struct { Word xx, xy, yx, yy; } Matrix;

static Word neg(Word a, Word p) {
    return a == 0 ? 0 : p - a;
}

static Word dot(Pair x, Pair y, Word p) {
    return (x.x*y.x + x.y*y.y) % p;
}

static Pair plus(Pair a, Pair b, Word p) {
    return (Pair){(a.x + b.x) % p, (a.y + b.y) % p};
}

static Pair minus(Pair a, Pair b, Word p) {
    return (Pair){(a.x + p - b.x) % p, (a.y + p - b.y) % p};
}

static bool same(Pair a, Pair b) {
    return a.x == b.x && a.y == b.y;
}

static Matrix transpose(Matrix a) {
    return (Matrix){a.xx, a.yx, a.xy, a.yy};
}

static Pair apply(Matrix a, Pair b, Word p) {
    return (Pair){(a.xx*b.x + a.xy*b.y) % p, (a.yx*b.x + a.yy*b.y) % p};
}

static Matrix times(Matrix a, Matrix b, Word p) {
    Pair u = apply(a, (Pair){b.xx, b.yx}, p);
    Pair v = apply(a, (Pair){b.xy, b.yy}, p);
    return (Matrix){u.x, v.x, u.y, v.y};
}

static bool equal(Matrix a, Matrix b) {
    return a.xx == b.xx && a.xy == b.xy && a.yx == b.yx && a.yy == b.yy;
}

static Matrix diagonal(Word d) {
    return (Matrix){d, 0, 0, d};
}

static Matrix power(Matrix a, unsigned j, Word p) {
    Matrix result = diagonal(1);
    while (j) {
        if (j & 1) result = times(result, a, p);
        a = times(a, a, p);
        j >>= 1;
    }
    return result;
}

static Matrix block(Word c, Word s, Word p) {
    c %= p;
    s %= p;
    return (Matrix){c, neg(s, p), s, c};
}

static bool rotation(Matrix base, Word d, unsigned j, Word p, Matrix *r) {
    *r = power(base, j, p);
    Word c = base.xx, s = base.yx;
    /* [f_(j+1), f_j]^T = companion^j [f_1, f_0]^T, f_j equal to
       D^j times either T_j(c/D) or (s/D) U_(j-1)(c/D). */
    Matrix companion = {(2*c) % p, neg(d*d % p, p), 1, 0};
    Matrix t = power(companion, j, p);
    Word cosine = (t.yx*c + t.yy) % p;
    Word sine = t.yx*s % p;
    if (!equal(*r, block(cosine, sine, p))) return false;
    Word scale2 = power(diagonal(d*d % p), j, p).xx;
    Word det = (r->xx*r->yy % p + p - r->xy*r->yx % p) % p;
    return det == scale2 && equal(times(transpose(*r), *r, p), diagonal(scale2));
}

static bool residue(int x, int y, Word d, unsigned m, unsigned n,
                    Word p, const int64_t *claims) {
    Matrix base = block((Word)((int64_t)p + x), (Word)((int64_t)p + y), p);
    Matrix rm, rn, rel;
    unsigned distance = n < m ? m - n : n - m;
    if (!rotation(base, d, m, p, &rm) || !rotation(base, d, n, p, &rn) ||
        !rotation(base, d, distance, p, &rel)) return false;
    if (n < m) rel = transpose(rel);
    /* Clear D^(m+n) on both sides. rel already carries D^|n-m|. */
    Matrix factor = power(diagonal(d), m+n-distance, p);
    if (!equal(times(transpose(rm), rn, p), times(factor, rel, p))) return false;
    Pair q = {2, p-3}, k = {p-1, 5};
    Word relative = dot(q, apply(rel, k, p), p);
    if (dot(apply(rm, q, p), apply(rn, k, p), p) != relative*factor.xx % p)
        return false;

    Matrix w = {2, p-1, 1, 3};
    Pair wh = apply(w, (Pair){5, p-2}, p);
    Pair bias = {p-3, 4}, err = {1, p-2};
    Pair key = plus(wh, bias, p);
    Pair full = apply(rn, key, p), rb = apply(rn, bias, p);
    Pair perturbed = apply(rn, plus(key, err, p), p);
    Pair diff = minus(perturbed, full, p);
    Matrix scale = power(diagonal(d), n, p);
    Word scale2 = scale.xx*scale.xx % p;
    Word norm = dot(full, full, p);
    if (!same(full, plus(apply(rn, wh, p), rb, p)) ||
        !same(diff, apply(rn, err, p)) ||
        norm != scale2*dot(key, key, p) % p ||
        dot(diff, diff, p) != scale2*dot(err, err, p) % p) return false;

    if (claims) {
        Pair gap = minus(rb, apply(scale, bias, p), p);
        const Word results[] = {rn.xx, rn.yx, relative, norm, dot(gap, gap, p)};
        for (size_t i = 0; i < 5; ++i)
            if ((int64_t)results[i] != claims[i]) return false;
    }
    return true;
}

/* Small signed integers suffice for the grouped-query witnesses. Entries of
 * Q, K, V are bounded by 2, those of D U by 25. Each unscaled score lies in
 * [-8,8], so a transformed moment has magnitude <= 3 * 2^16 * 100.
 */
typedef struct { int64_t x, y; } Vec;

static Vec transform(Vec v, int c, int s, int sign) {
    return (Vec){c*v.x + sign*s*v.y, -s*v.x + sign*c*v.y};
}

static bool heads(int c, int s, int d, int sign, const int64_t *claims) {
    static const Vec q[] = {{2,-1}, {-1,2}, {1,2}, {-2,-1}};
    static const Vec k[][3] = {{{1,0}, {-1,2}, {0,-2}}, {{0,1}, {1,1}, {-2,0}}};
    static const Vec v[][3] = {{{-1,1}, {2,0}, {0,2}}, {{1,-2}, {-2,2}, {1,1}}};
    static const unsigned expanded[] = {0, 0, 1, 1};
    Vec u = transform((Vec){1, 0}, c, s, sign);
    Vec w = transform((Vec){0, 1}, c, s, sign);
    if (u.x*w.x + u.y*w.y != 0 || u.x*u.x + u.y*u.y != d*d ||
        w.x*w.x + w.y*w.y != d*d) return false;
    for (unsigned h = 0; h < 4; ++h) {
        Vec query = transform(q[h], c, s, sign);
        Vec plain = {0, 0}, gauged = {0, 0};
        int64_t sum = 0;
        for (unsigned j = 0; j < 3; ++j) {
            Vec key = k[expanded[h]][j], value = v[expanded[h]][j];
            Vec kg = transform(k[h/2][j], c, s, sign);
            Vec vg = transform(v[h/2][j], c, s, sign);
            int64_t score = q[h].x*key.x + q[h].y*key.y;
            if (score < -8 || score > 8 ||
                query.x*kg.x + query.y*kg.y != d*d*score) return false;
            int64_t weight = INT64_C(1) << (score + 8);
            sum += weight;
            plain.x += value.x*weight;
            plain.y += value.y*weight;
            gauged.x += vg.x*weight;
            gauged.y += vg.y*weight;
        }
        if (sum != claims[3*h] || plain.x != claims[3*h+1] ||
            plain.y != claims[3*h+2]) return false;
        if (gauged.x*u.x + gauged.y*u.y != d*d*plain.x ||
            gauged.x*w.x + gauged.y*w.y != d*d*plain.y) return false;
    }
    return true;
}

static bool coprime(int a, int b) {
    while (b) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a == 1 || a == -1;
}

static bool odd_prime(uint32_t p) {
    for (uint32_t k = 3; k*k <= p; k += 2)
        if (p % k == 0) return false;
    return true;
}

bool rotary_verify(const int64_t *f, size_t count) {
    if (!f || count != 21 || f[0] < -5 || f[0] > 5 || f[1] < 1 || f[1] > 5 ||
        f[2] < 0 || f[2] > 8192 || f[3] < 0 || f[3] > 8192) return false;
    int a = (int)f[0], b = (int)f[1];
    int x = b*b - a*a, y = 2*a*b, d = a*a + b*b;
    if (!coprime(a, b) || d > 25) return false;
    unsigned m = (unsigned)f[2], n = (unsigned)f[3];
    if (!heads(x, y, d, (m+n) % 2 ? -1 : 1, f+9) ||
        !residue(x, y, d, m, n, 1000000007, f+4)) return false;

    /*
     * Exact zero test by the Chinese remainder theorem. Matrix powers have
     * entries bounded by (2D)^j. The companion recurrence bounds each
     * cleared Chebyshev component by (3D)^j. For M=max(m,n), differences
     * involve at most two matrix entries multiplied together, or a single
     * Chebyshev component. In the relative identity the degrees add to
     * |m-n| + 2 min(m,n) = m+n. Fixed vector coefficients, sums and
     * differences cost < 2^64 (even a squared norm uses < 2^16).
     * Thus every absolute residual is strictly below 2^(12 M + 64),
     * since 2D <= 50 and 3D <= 75. Distinct primes greater than 2^30
     * force zero once their product exceeds that bound.
     */
    unsigned bits = 12*(m > n ? m : n) + 64;
    for (uint32_t p = (1u<<30) + 1; p < (1u<<31); p += 2) {
        if (!odd_prime(p)) continue;
        if (!residue(x, y, d, m, n, p, NULL)) return false;
        if (bits <= 30) return true;
        bits -= 30;
    }
    return false;
}
