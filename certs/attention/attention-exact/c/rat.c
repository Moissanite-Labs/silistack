#include "rat.h"

jmp_buf arithmetic_error;

static I plus(I a, I b) {
    I x;
    if (__builtin_add_overflow(a,b,&x)) longjmp(arithmetic_error,1);
    return x;
}

static I times(I a, I b) {
    I x;
    if (__builtin_mul_overflow(a,b,&x)) longjmp(arithmetic_error,1);
    return x;
}

/* Reject INT128_MIN as well, so absolute value is always representable. */
static I magnitude(I a) {
    return a < 0 ? times(a,-1) : a;
}

static I gcd(I a, I b) {
    a = magnitude(a);
    b = magnitude(b);
    while (b) {
        I r = a % b;
        a = b;
        b = r;
    }
    return a;
}

Rat rat(I n, I d) {
    if (!d) longjmp(arithmetic_error,1);
    I g = gcd(n,d);
    if (d < 0) g = -g;
    return (Rat){n/g,d/g};
}

Rat neg(Rat a) { return (Rat){times(a.n,-1),a.d}; }
Rat absq(Rat a) { return (Rat){magnitude(a.n),a.d}; }

Rat add(Rat a, Rat b) {
    I g = gcd(a.d,b.d), u = a.d/g, v = b.d/g;
    return rat(plus(times(a.n,v),times(b.n,u)),times(u,b.d));
}

Rat sub(Rat a, Rat b) { return add(a,neg(b)); }

Rat mul(Rat a, Rat b) {
    I g = gcd(a.n,b.d), h = gcd(b.n,a.d);
    return rat(times(a.n/g,b.n/h),times(a.d/h,b.d/g));
}

Rat divq(Rat a, Rat b) { return mul(a,rat(b.d,b.n)); }

int cmp(Rat a, Rat b) {
    I g = gcd(a.d,b.d);
    I x = times(a.n,b.d/g), y = times(b.n,a.d/g);
    return (x > y) - (x < y);
}

bool eq(Rat a, Rat b) { return a.n == b.n && a.d == b.d; }
