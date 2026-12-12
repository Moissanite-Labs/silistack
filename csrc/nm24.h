#ifndef NM24_H
#define NM24_H

#include <stddef.h>
#include <stdint.h>

enum nm24_isa { NM24_AUTO, NM24_SCALAR, NM24_AVX2, NM24_AVX512F };
enum nm24_status { NM24_OK, NM24_INVALID, NM24_UNSUPPORTED };

/* Returns 1 for an available implementation, 0 for any other selector. */
int nm24_available(int isa);

/*
 * Compute out = A B, with contiguous row-major A[m,k], B[k,n], out[m,n].
 * All dimensions are positive, k is divisible by four. The caller supplies
 * naturally aligned, full-length buffers. The output must be disjoint from
 * the inputs. No additional vector alignment or readable padding is needed.
 *
 * Each row has k/4 groups. Group g stores two entries in values[m,k/2] at
 * 2*g and 2*g+1. Within a metadata row of ceil(k/8) bytes, nibble g is
 * i | (j << 2), with 0 <= i < j < 4. Even groups use the low nibble.
 * An unused high nibble must be zero. A retained entry may have value zero.
 *
 * Both interfaces conservatively require k * max_abs_input^2 <= INT64_MAX
 * and each buffer's byte count <= PTRDIFF_MAX (including dense A). Return
 * NM24_OK on success. Invalid arguments or unavailable ISA leave out intact.
 */
int nm24_i8(int isa, size_t m, size_t k, size_t n, const uint8_t *meta,
            const int8_t *values, const int8_t *b, int64_t *out);
int nm24_i16(int isa, size_t m, size_t k, size_t n, const uint8_t *meta,
             const int16_t *values, const int16_t *b, int64_t *out);
int nm24_dense_i8(size_t m, size_t k, size_t n, const int8_t *a,
                  const int8_t *b, int64_t *out);
int nm24_dense_i16(size_t m, size_t k, size_t n, const int16_t *a,
                   const int16_t *b, int64_t *out);

#endif
