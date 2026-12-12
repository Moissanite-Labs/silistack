#ifndef HADAMARD_FWHT_H
#define HADAMARD_FWHT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Includes OS support for the extended register state. */
bool fwht_avx512(void);

/*
 * Replace v by H_n D v for powers of two in [2,8192] or n=12*128.
 * Supply n writable entries and either NULL (D=I) or a disjoint array
 * of n signs. vector=false forces scalar, true requires AVX-512F.
 * Reject unsupported calls or |v_i| > INT32_MAX/n without modifying v.
 */
bool fwht(int32_t *v, const int32_t *signs, size_t n, bool vector);

#endif
