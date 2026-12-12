#ifndef SPECULATIVE_H
#define SPECULATIVE_H

#include <stddef.h>
#include <stdint.h>

/*
 * Fused overlap, residual and inclusive residual prefix sums.
 * Each input is a length-n vector of token masses summing to the same
 * positive uint32_t denominator d. Both outputs must have room for n
 * entries and must be disjoint from each other and the inputs. No SIMD
 * alignment required. The hot loops assume valid inputs. Return overlap.
 */
uint32_t sc_scalar(const uint32_t *p, const uint32_t *q, size_t n,
                   uint32_t *res, uint32_t *cdf);
uint32_t sc_avx512(const uint32_t *p, const uint32_t *q, size_t n,
                  uint32_t *res, uint32_t *cdf);

/* sc_avx512 dispatches to sc_scalar when this returns zero. */
int sc_has_avx512(void);

/*
 * First index with cdf[i] > ticket, or n if no such index exists.
 * Supply a uniform integer in [0, d - overlap) only on rejection.
 */
size_t sc_draw(const uint32_t *cdf, size_t n, uint32_t ticket);

/* Check inputs, proposed outputs and exact losslessness. Return 1 on success. */
int sc_verify(const uint32_t *p, const uint32_t *q, size_t n, uint32_t d,
              const uint32_t *res, const uint32_t *cdf, uint32_t overlap);

#endif
