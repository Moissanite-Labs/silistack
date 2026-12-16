#ifndef KV_RAT_H
#define KV_RAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Bounded replay of small rational witnesses. Reserve INT64_MIN and d <= 0.
 * Failure propagates through every operation, including multiplication by zero.
 * Inputs at the ABI boundary are reduced by the caller. */
typedef struct { int64_t n, d; } Rat;
#define ZERO ((Rat){0, 1})
#define ONE ((Rat){1, 1})
#define INVALID_RAT ((Rat){0, 0})

static inline bool valid_rat(Rat x) {
    return x.d > 0 && x.n != INT64_MIN;
}

static inline int64_t magnitude(int64_t x) {
    return x < 0 ? -x : x;
}

/* Arguments are nonnegative and at least one is positive. */
static inline int64_t gcd64(int64_t a, int64_t b) {
    while (b) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline Rat rat(int64_t n, int64_t d) {
    if (d <= 0 || n == INT64_MIN) return INVALID_RAT;
    int64_t g = gcd64(magnitude(n), d);
    return (Rat){n / g, d / g};
}

static inline bool eq(Rat a, Rat b) {
    return valid_rat(a) && a.n == b.n && a.d == b.d;
}

static inline bool fits(int64_t a, int64_t b) {
    return a == 0 || magnitude(b) <= INT64_MAX / magnitude(a);
}

static inline Rat mul(Rat a, Rat b) {
    if (!valid_rat(a) || !valid_rat(b)) return INVALID_RAT;
    int64_t g = gcd64(magnitude(a.n), b.d);
    int64_t h = gcd64(magnitude(b.n), a.d);
    int64_t p = a.n / g, q = b.n / h, r = a.d / h, s = b.d / g;
    if (!fits(p, q) || !fits(r, s)) return INVALID_RAT;
    return rat(p * q, r * s);
}

static inline Rat add(Rat a, Rat b) {
    if (!valid_rat(a) || !valid_rat(b)) return INVALID_RAT;
    int64_t g = gcd64(a.d, b.d);
    int64_t p = b.d / g, q = a.d / g;
    if (!fits(a.n, p) || !fits(b.n, q) || !fits(a.d, p)) return INVALID_RAT;
    int64_t u = a.n * p, v = b.n * q;
    if ((v > 0 && u > INT64_MAX - v) || (v < 0 && u < -INT64_MAX - v))
        return INVALID_RAT;
    return rat(u + v, a.d * p);
}

static inline Rat sub(Rat a, Rat b) {
    if (!valid_rat(b)) return INVALID_RAT;
    return add(a, (Rat){-b.n, b.d});
}

#endif
