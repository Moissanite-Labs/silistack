#ifndef SPARSE_OBS_SPMV_H
#define SPARSE_OBS_SPMV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Caller owns disjoint row-major buffers. m > 0, k a positive multiple
 * of 4 <= INT32_MAX, m*k*sizeof(int16_t) representable as size_t.
 * Dense, meta and vals row strides are k, ceil(k/8) and k/2 elements.
 * x has k entries, y has m. On false, discard any partial output.
 *
 * A nibble is i0 | (i1 << 2) for i0 < i1. Even groups occupy low
 * nibbles and any unused high nibble is zero. Values are nonzero
 * and paired in increasing index order.
 */
bool s24_pack(size_t m, size_t k, const int16_t *dense,
              uint8_t *meta, int16_t *vals);
bool s24_unpack(size_t m, size_t k, const uint8_t *meta,
                const int16_t *vals, int16_t *dense);

/* Supply unchanged packed buffers validated by s24_pack or s24_unpack.
 * The hot loop does no redundant validation. Set scalar to bypass SIMD. */
bool s24_spmv(size_t m, size_t k, const uint8_t *meta, const int16_t *vals,
              const int16_t *x, int64_t *y, bool scalar);
bool s24_dense(size_t m, size_t k, const int16_t *dense,
               const int16_t *x, int64_t *y, bool scalar);
bool s24_avx512f(void);

#endif
