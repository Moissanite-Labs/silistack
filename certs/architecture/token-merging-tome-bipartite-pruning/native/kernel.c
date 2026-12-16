#include "engine.h"
#include "lanes.h"

#define COLUMN(c) load(data + (c)*stride + i)
#define CHECK(c,x) errors = either(errors, diff(COLUMN(c), (x)))

static uint32_t fold(I errors)
{
    uint32_t lanes[WIDTH], flags = 0;
    store(lanes, errors);
    for (unsigned k = 0; k < WIDTH; ++k)
        flags |= lanes[k];
    return flags;
}

static inline I square(I x)
{
    return mul(x, x);
}

static inline I norm(I x, I y)
{
    return add(square(x), square(y));
}

typedef struct { I dest, num, den; } Edge;

/* Within a row the source norm cancels. Strict comparisons favour the
   smaller index on ties. An absent fourth token has zero dot and norm,
   so the comparison for destination 3 is then always false. */
static inline Edge best(I x, I y, I u, I v, I w, I z)
{
    I a = square(add(mul(x, u), mul(y, v)));
    I b = square(add(mul(x, w), mul(y, z)));
    I left = norm(u, v), right = norm(w, z);
    I dest = pick(gt(mul(b, left), mul(a, right)), constant(3), constant(1));
    I num = pick(eq(dest, constant(1)), a, b);
    I den = mul(norm(x, y), pick(eq(dest, constant(1)), left, right));
    return (Edge){dest, num, den};
}

static inline I moment(I a, I x, I b, I y, I c, I z)
{
    return add(add(mul(a, x), mul(b, y)), mul(c, z));
}

uint32_t MATCH(const uint32_t *data, size_t stride, size_t i, size_t end)
{
    I errors = constant(0);
    const I zero = constant(0), one = constant(1), two = constant(2);
    for (; end - i >= WIDTH; i += WIDTH) {
        I x = COLUMN(0), y = COLUMN(1), u = COLUMN(2), v = COLUMN(3);
        I h = COLUMN(4), k = COLUMN(5), w = COLUMN(6), z = COLUMN(7);
        I a = COLUMN(8), b = COLUMN(9), c = COLUMN(10), d = COLUMN(11);
        I r = COLUMN(12), p = COLUMN(13), q = COLUMN(14);
        I n = pick(eq(d, zero), constant(3), constant(4));
        CHECK(15, sub(n, r));
        CHECK(16, square(sub(n, r)));
        CHECK(17, square(n));

        Edge l = best(x, y, u, v, w, z), m = best(h, k, u, v, w, z);
        I first = pick(gt(mul(m.num, l.den), mul(l.num, m.den)), two, zero);
        I dest0 = pick(gt(r, shift(first, 1)), l.dest, zero);
        I dest2 = pick(gt(r, sub(one, shift(first, 1))), m.dest, zero);
        CHECK(18, l.dest);
        CHECK(19, m.dest);
        CHECK(20, first);
        CHECK(21, dest0);
        CHECK(22, dest2);

        I a1 = pick(eq(dest0, one), a, zero), c1 = pick(eq(dest2, one), c, zero);
        I a3 = pick(eq(dest0, constant(3)), a, zero);
        I c3 = pick(eq(dest2, constant(3)), c, zero);
        CHECK(23, add(b, add(a1, c1)));
        CHECK(24, moment(b, u, a1, x, c1, h));
        CHECK(25, moment(b, v, a1, y, c1, k));
        CHECK(26, add(d, add(a3, c3)));
        CHECK(27, moment(d, w, a3, x, c3, h));
        CHECK(28, moment(d, z, a3, y, c3, k));

        /* On the bounded domain, unsigned differences squared modulo
           2^32 give the true squares, even for negative differences. */
        I distance = norm(sub(x, u), sub(y, v));
        CHECK(29, mul(mul(a, b), distance));
        CHECK(30, add(a, b));
        CHECK(31, mul(a, distance));

        /* Two copies of (x,y) and a background (h,k), before and after
           coalescence. Compare both masses and both output coordinates. */
        I ap = mul(a, p), bp = mul(b, p), cq = mul(c, q);
        I combined = mul(add(a, b), p);
        CHECK(32, add(ap, bp));
        CHECK(33, add(add(ap, bp), cq));
        CHECK(34, moment(ap, x, bp, x, cq, h));
        CHECK(35, moment(ap, y, bp, y, cq, k));
        CHECK(36, combined);
        CHECK(37, add(combined, cq));
        CHECK(38, add(mul(combined, x), mul(cq, h)));
        CHECK(39, add(mul(combined, y), mul(cq, k)));
        /* Drop both multiplicities after merging. */
        CHECK(40, p);
        CHECK(41, add(p, q));
        CHECK(42, add(mul(p, x), mul(q, h)));
        CHECK(43, add(mul(p, y), mul(q, k)));
    }
    uint32_t flags = fold(errors);
#if WIDTH > 1
    if (i < end)
        flags |= match_scalar(data, stride, i, end);
#endif
    return flags;
}

/* Round a positive normal to 11 significant bits. All products of two
   half significands are exact in binary32 here. For the division, a
   non-midpoint quotient is separated from a half midpoint by at least
   1/(2048*2047) in its binade, more than a single-precision ulp. */
static inline F half(F value)
{
    I x = bits(value);
    I odd = both(shift(x, 13), constant(1));
    return real(both(add(x, add(constant(4095), odd)), constant(-8192)));
}

static inline F half_dot(F x, F y, F u, F v)
{
    return half(sum(half(product(x, u)), half(product(y, v))));
}

uint32_t SCORE(const uint32_t *data, size_t stride, size_t i, size_t end)
{
    I errors = constant(0);
    for (; end - i >= WIDTH; i += WIDTH) {
        I a = COLUMN(0), b = COLUMN(1), c = COLUMN(2), d = COLUMN(3);
        CHECK(4, square(add(mul(a, c), mul(b, d))));
        CHECK(5, mul(norm(a, b), norm(c, d)));

        /* Coordinates count eighths. The factor cancels in the quotient.
           Keep the scaled products in binary32's wider exponent range. */
        F x = convert(a), y = convert(b), u = convert(c), v = convert(d);
        F t = half_dot(x, y, u, v);
        F s = half(product(t, t));
        F z = half(product(half_dot(x, y, x, y), half_dot(u, v, u, v)));
        I h = bits(half(quotient(s, z)));
        CHECK(6, sub(shift(h, 13), constant(112 * 1024)));

        F xy = sum(product(x, u), product(y, v));
        F xx = sum(product(x, x), product(y, y));
        F yy = sum(product(u, u), product(v, v));
        CHECK(7, bits(quotient(product(xy, xy), product(xx, yy))));
    }
    uint32_t flags = fold(errors);
#if WIDTH > 1
    if (i < end)
        flags |= score_scalar(data, stride, i, end);
#endif
    return flags;
}
