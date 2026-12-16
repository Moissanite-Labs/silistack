#ifndef TERNARY_H
#define TERNARY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ternary_path {
    TERNARY_AUTO = 0,
    TERNARY_SCALAR = 1,
    TERNARY_AVX2 = 2,
    TERNARY_AVX512 = 4
};

enum ternary_status {
    TERNARY_OK = 0,
    TERNARY_ARGUMENT = 1,
    TERNARY_FORMAT = 2,
    TERNARY_UNSUPPORTED = 3
};

/* Bitwise union of the explicit paths available to this process. */
unsigned ternary_paths(void);

/*
 * Compute y[r] = sum_j w[r,j] * x[j] * scales[r, j / 64].
 * Pass AUTO for the widest available implementation or one explicit path.
 * Dimensions are in [1, INT32_MAX]. Supply non-overlapping arrays with
 * exactly these lengths, where blocks = ceil(cols / 64).
 *
 *   masks   rows * blocks little-endian 64-bit presence words in row order
 *   signs   ceil(popcount(masks) / 8) bytes, one bit per present entry
 *   scales  rows * blocks signed 16-bit integers in row order
 *   x, y    cols inputs and rows outputs, respectively
 *
 * Both bit streams run low bit first. Sign bit 1 denotes -1. The sign
 * cursor continues across rows. All unused high bits must be zero.
 * Only a zero-length signs buffer may be NULL. Typed arrays must have
 * natural alignment. The caller owns storage and keeps inputs immutable
 * throughout the call. Errors leave y untouched.
 */
int ternary_gemv(unsigned path, size_t rows, size_t cols,
                 const uint8_t *masks, size_t mask_bytes,
                 const uint8_t *signs, size_t sign_bytes,
                 const int16_t *scales, size_t scale_count,
                 const int16_t *x, size_t x_count, int64_t *y, size_t y_count);

#ifdef __cplusplus
}
#endif
#endif
