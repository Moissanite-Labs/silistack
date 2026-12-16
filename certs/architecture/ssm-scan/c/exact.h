#ifndef EXACT_H
#define EXACT_H

#include <stdio.h>
#include <stdlib.h>

/* Keep numerator and denominator in the symmetric signed range. All
 * intermediate results must also fit. No implicit wrap or approximations. */
typedef __int128 Wide;
typedef unsigned __int128 UWide;
typedef struct { Wide n, d; } Rat;
#define WIDE_MAX ((Wide)(((UWide)1 << 127) - 1))

_Noreturn static void fail(const char *msg) {
    fprintf(stderr, "verification failed: %s\n", msg);
    exit(1);
}

static inline void require(int condition, const char *msg) {
    if (!condition) fail(msg);
}

static inline Wide checked_value(Wide x) {
    require(x >= -WIDE_MAX, "signed range");
    return x;
}

static inline Wide checked_add(Wide a, Wide b) {
    Wide result;
    if (__builtin_add_overflow(a, b, &result)) fail("addition overflow");
    return checked_value(result);
}

static inline Wide checked_mul(Wide a, Wide b) {
    Wide result;
    if (__builtin_mul_overflow(a, b, &result)) fail("multiplication overflow");
    return checked_value(result);
}

static inline Wide magnitude(Wide a) {
    return a < 0 ? -checked_value(a) : a;
}

static inline Wide common_factor(Wide a, Wide b) {
    a = magnitude(a);
    b = magnitude(b);
    while (b) {
        Wide t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline Rat ri(Wide n) {
    return (Rat){checked_value(n), 1};
}

static inline Rat rat(Wide n, Wide d) {
    require(d != 0, "zero denominator");
    Wide g = common_factor(n, d);
    if (d < 0) g = -g;
    return (Rat){n / g, d / g};
}

static inline Rat neg(Rat a) {
    return (Rat){-a.n, a.d};
}

static inline Rat add(Rat a, Rat b) {
    if (!a.n) return b;
    if (!b.n) return a;
    Wide g = common_factor(a.d, b.d);
    Wide na = checked_mul(a.n, b.d / g);
    Wide nb = checked_mul(b.n, a.d / g);
    Wide n = checked_add(na, nb);
    Wide h = common_factor(n, g);
    return (Rat){n / h, checked_mul(a.d / g, b.d / h)};
}

static inline Rat sub(Rat a, Rat b) {
    return add(a, neg(b));
}

static inline Rat mul(Rat a, Rat b) {
    if (!a.n || !b.n) return ri(0);
    Wide g = common_factor(a.n, b.d);
    Wide h = common_factor(b.n, a.d);
    return (Rat){checked_mul(a.n / g, b.n / h), checked_mul(a.d / h, b.d / g)};
}

static inline Rat divide(Rat a, Rat b) {
    require(b.n != 0, "division by zero");
    return mul(a, b.n > 0 ? (Rat){b.d, b.n} : (Rat){-b.d, -b.n});
}

static inline int eq(Rat a, Rat b) {
    return a.n == b.n && a.d == b.d;
}

static inline int positive(Rat a) {
    return a.n > 0;
}

#endif
