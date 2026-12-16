#ifndef TERNARY_H
#define TERNARY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define TERNARY_MAX_K (INT32_MAX / 127)

/*
 * Rows contain ceil(k / 5) bytes, with digits (trit + 1) in ascending
 * powers of three. An incomplete byte must use digit 1 in unused places.
 * Unpack writes k signed trits. Both matrix operations take k activations
 * in [-127,127] and write rows signed integer sums before scaling.
 *
 * Supply disjoint buffers of these sizes. All functions require positive
 * dimensions and k <= TERNARY_MAX_K. Discard outputs on a false return.
 * The caller must check CPU support before selecting a vector routine.
 */
bool scalar_unpack(const uint8_t *packed, size_t k, int8_t *trits);
bool avx2_unpack(const uint8_t *packed, size_t k, int8_t *trits);
bool avx512_unpack(const uint8_t *packed, size_t k, int8_t *trits);

bool scalar_gemv(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out);
bool avx2_gemv(const uint8_t *packed, size_t rows, size_t k,
               const int8_t *x, int32_t *out);
bool avx512_gemv(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out);

bool scalar_lut4(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out);
bool avx2_lut4(const uint8_t *packed, size_t rows, size_t k,
               const int8_t *x, int32_t *out);
bool avx512_lut4(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out);

#endif
