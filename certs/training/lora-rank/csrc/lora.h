#ifndef LORA_H
#define LORA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum lora_isa {
    LORA_SCALAR = 0, LORA_AVX2 = 1, LORA_AVX512F = 2, LORA_AUTO = 3
};

enum lora_status {
    LORA_OK = 0, LORA_INVALID = 1, LORA_UNAVAILABLE = 2,
    LORA_RANGE = 3, LORA_MISMATCH = 4
};

/* Returns 1 for a compiled and usable path. Auto prefers AVX-512F, then
 * AVX2, then scalar. Define LORA_NO_SIMD at build time for scalar only. */
int lora_available(int isa);

/* All arrays are contiguous and matrices are row-major. Supply W[m,n],
 * A[r,n], B[m,r], x[n], y[m], scratch[r], merged[m,n], expected[m].
 * Provide disjoint, suitably sized writable buffers separate from inputs.
 * Each dimension must be in [1, INT32_MAX] and each array must fit in
 * PTRDIFF_MAX bytes. Only read outputs after a successful return.
 *
 * All products are exact integer products with no rescaling. To bound all
 * partial sums regardless of reduction order, let S = sum(abs(x)) and
 * M = 128 + r * max(abs(A)) * max(abs(B)). Merge requires M <= INT64_MAX.
 * Fused and verify additionally require M*S <= INT64_MAX. Dense requires
 * max(abs(merged))*S <= INT64_MAX. A failed bound returns LORA_RANGE
 * even if cancellation would make the final result representable. */

/* y = W*x + B*(A*x). On success scratch contains A*x. */
int lora_fused(int isa, size_t m, size_t n, size_t r, const int8_t *w,
               const int16_t *a, const int32_t *b, const int16_t *x,
               int64_t *y, int64_t *scratch);

/* merged = W + B*A. */
int lora_merge(size_t m, size_t n, size_t r, const int8_t *w,
               const int16_t *a, const int32_t *b, int64_t *merged);

/* y = merged*x. */
int lora_dense(int isa, size_t m, size_t n, const int64_t *merged,
               const int16_t *x, int64_t *y);

/* Independently evaluate (W + B*A)*x entry by entry without scratch.
 * Returns LORA_MISMATCH if any result differs from expected. */
int lora_verify(size_t m, size_t n, size_t r, const int8_t *w,
                const int16_t *a, const int32_t *b, const int16_t *x,
                const int64_t *expected);

#ifdef __cplusplus
}
#endif
#endif
