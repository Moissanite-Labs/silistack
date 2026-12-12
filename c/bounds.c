#include "bounds.h"
#include "rat.h"

enum { MAX_KEYS = 32, MAX_DIM = 16 };
typedef struct { Rat inf, sq; } Distance;

static const Rat zero = {0, 1};
static const Rat one = {1, 1};

static Distance measure(const Rat *a, const Rat *b, size_t d) {
    Distance result = {zero, zero};
    for (size_t j = 0; j < d; ++j) {
        Rat component = absq(sub(a[j], b[j]));
        if (cmp(component, result.inf) > 0) result.inf = component;
        result.sq = add(result.sq, mul(component, component));
    }
    return result;
}

static void include(Distance *radius, Distance x) {
    if (cmp(x.inf, radius->inf) > 0) radius->inf = x.inf;
    if (cmp(x.sq, radius->sq) > 0) radius->sq = x.sq;
}

static Distance scaled(Distance x, Rat factor) {
    return (Distance){mul(x.inf, factor), mul(x.sq, mul(factor, factor))};
}

static bool within(Distance x, Distance bound) {
    return cmp(x.inf, bound.inf) <= 0 && cmp(x.sq, bound.sq) <= 0;
}

static bool matches(const int64_t *claim, Rat x) {
    return x.n == claim[0] && x.d == claim[1];
}

/* A unit sink and four semantic keys with base-two logits -6.
   The last four keys still have uniform conditional probability. */
static bool uniform_sink(const int64_t *masses, int64_t den, size_t n) {
    if (n != 5) return false;
    Rat semantic = rat(4, 64), total = add(one, semantic);
    if (cmp(total, one) < 0 || cmp(semantic, one) >= 0) return false;
    Rat sink = rat(masses[0], den);
    if (!eq(sink, divq(one, total))) return false;
    for (size_t i = 1; i < n; ++i) {
        Rat p = rat(masses[i], den);
        if (!eq(divq(p, sub(one, sink)), rat(1, 4))) return false;
    }
    return true;
}

bool bounds_verify(const int64_t *f, size_t count) {
    if (count < 6 || f[0] < 0 || f[0] > 4 ||
        f[1] < 1 || f[1] > MAX_KEYS || f[2] < 1 || f[2] > MAX_DIM ||
        f[3] < 1 || f[3] > 512 || f[4] < 1 || f[4] > 128) return false;
    const size_t n = (size_t) f[1], d = (size_t) f[2];
    if (count != 6 + n + n * d + 2 * (7 + 2 * d)) return false;
    const int64_t kind = f[0], den = f[3], scale = f[4], mask = f[5];
    const int64_t *mass = f + 6, *values = mass + n, *claims = values + n * d;
    const int64_t limit = INT64_C(1) << n;
    if (mask <= 0 || mask >= limit || (kind >= 2 && mask != limit - 2)) return false;

    int64_t total = 0, retained = 0;
    bool keep[MAX_KEYS];
    Rat v[MAX_KEYS][MAX_DIM];
    for (size_t i = 0; i < n; ++i) {
        if (mass[i] < 0 || mass[i] > den || (kind && !mass[i])) return false;
        keep[i] = (mask & (INT64_C(1) << i)) != 0;
        total += mass[i];
        if (keep[i]) retained += mass[i];
        for (size_t j = 0; j < d; ++j) {
            int64_t x = values[i * d + j];
            if (x < -256 || x > 256 || (kind >= 2 && i == 0 && x)) return false;
            v[i][j] = rat(x, scale);
        }
    }
    if (total != den || retained <= 0) return false;
    Rat eps = rat(den - retained, den), ratio = rat(den - retained, retained);
    if (!matches(claims, eps)) return false;
    if (kind == 3 && !eq(eps, rat(19, 20))) return false;
    if (kind == 4 && !uniform_sink(mass, den, n)) return false;

    Rat full[MAX_DIM], pruned[MAX_DIM];
    for (size_t j = 0; j < d; ++j) {
        /* sum(mass) <= 512 and |value numerator| <= 256, so each
           partial sum has magnitude at most 2^17. */
        int64_t all_sum = 0, kept_sum = 0;
        for (size_t i = 0; i < n; ++i) {
            int64_t term = mass[i] * values[i * d + j];
            all_sum += term;
            if (keep[i]) kept_sum += term;
        }
        full[j] = rat(all_sum, den * scale);
        pruned[j] = rat(kept_sum, retained * scale);
        if (!matches(claims + 2 + 2 * j, full[j]) ||
            !matches(claims + 2 + 2 * (d + j), pruned[j])) return false;

        Rat rhs = zero;
        for (size_t i = 0; i < n; ++i) {
            if (keep[i]) continue;
            Rat weight = rat(mass[i], retained);
            rhs = add(rhs, mul(weight, sub(full[j], v[i][j])));
        }
        Rat delta = sub(pruned[j], full[j]);
        if (!eq(delta, rhs)) return false;
        if (kind >= 2 && !eq(full[j], mul(sub(one, eps), pruned[j]))) return false;
        if (kind == 3 && !eq(delta, mul(rat(19, 1), full[j]))) return false;
    }

    Distance error = measure(pruned, full, d);
    Distance radius = {zero, zero}, diameter = {zero, zero};
    if ((kind == 1 || kind == 3) && !error.inf.n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!keep[i]) include(&radius, measure(full, v[i], d));
        for (size_t k = 0; k < i; ++k) {
            Distance pair = measure(v[i], v[k], d);
            if (kind == 1 && keep[i] == keep[k] && pair.inf.n) return false;
            include(&diameter, pair);
        }
    }
    Distance bound = scaled(radius, ratio), tight = scaled(diameter, eps);
    if (!within(error, bound) || !within(bound, scaled(diameter, ratio)) ||
        !within(error, tight)) return false;
    /* Test the reverse inequalities too for the two-cluster equality case. */
    if (kind == 1 && (!within(bound, error) || !within(tight, error))) return false;
    const int64_t *tail = claims + 2 + 4 * d;
    return matches(tail, error.inf) && matches(tail + 2, error.sq) &&
           matches(tail + 4, bound.inf) && matches(tail + 6, bound.sq) &&
           matches(tail + 8, diameter.inf) && matches(tail + 10, diameter.sq);
}
