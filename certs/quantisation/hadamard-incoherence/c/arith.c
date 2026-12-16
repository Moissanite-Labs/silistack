#include "cert.h"
#include <stdio.h>
#include <stdlib.h>

void check(bool ok, const char *reason)
{
    if (!ok) {
        fprintf(stderr, "rejected: %s\n", reason);
        exit(EXIT_FAILURE);
    }
}

wide add(wide a, wide b)
{
    wide out;
    check(!__builtin_add_overflow(a, b, &out), "addition overflow");
    return out;
}

wide sub(wide a, wide b)
{
    wide out;
    check(!__builtin_sub_overflow(a, b, &out), "subtraction overflow");
    return out;
}

wide mul(wide a, wide b)
{
    wide out;
    check(!__builtin_mul_overflow(a, b, &out), "multiplication overflow");
    return out;
}

wide mag(wide x)
{
    return x < 0 ? sub(0, x) : x;
}
