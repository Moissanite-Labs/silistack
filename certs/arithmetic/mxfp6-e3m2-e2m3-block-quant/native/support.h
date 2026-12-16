#ifndef MX_SUPPORT_H
#define MX_SUPPORT_H

#include "mx.h"
#include <stddef.h>

/* Only the selected translation units may execute extended instructions. */
static inline size_t mx_available(const mx_kernel *paths[3])
{
    size_t n = 0;
    paths[n++] = &mx_scalar;
    if (__builtin_cpu_supports("avx2"))
        paths[n++] = &mx_avx2;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2"))
        paths[n++] = &mx_avx512f;
    return n;
}

#endif
