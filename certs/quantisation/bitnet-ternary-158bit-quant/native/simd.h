#ifndef TERNARY_SIMD_H
#define TERNARY_SIMD_H

#include "internal.h"
#include <immintrin.h>
#include <string.h>

/*
 * One two-bit field per trit. A set low bit means add, a set high bit
 * means subtract. Enumerating each new leading digit in the order
 * -1, 0, +1 puts these fields in base-three byte order at compile time.
 */
#define THREE(p)  ((p) | 2), (p), ((p) | 1)
#define NINE(p)   THREE((p) | 8), THREE(p), THREE((p) | 4)
#define ROW27(p)  NINE((p) | 32), NINE(p), NINE((p) | 16)
#define ROW81(p)  ROW27((p) | 128), ROW27(p), ROW27((p) | 64)
static const int32_t signs[243] = {ROW81(512), ROW81(0), ROW81(256)};
#undef THREE
#undef NINE
#undef ROW27
#undef ROW81

/* For the j-th unpacked trit, select lane j/5 and bits 2*(j%5). */
#define FIVE(n) n,n,n,n,n
static const int32_t lanes[80] = {
    FIVE(0), FIVE(1), FIVE(2), FIVE(3), FIVE(4), FIVE(5), FIVE(6), FIVE(7),
    FIVE(8), FIVE(9), FIVE(10), FIVE(11), FIVE(12), FIVE(13), FIVE(14), FIVE(15)
};
#undef FIVE
#define FIELD_PAIR 0,2,4,6,8,0,2,4,6,8
static const int32_t shifts[80] = {
    FIELD_PAIR, FIELD_PAIR, FIELD_PAIR, FIELD_PAIR,
    FIELD_PAIR, FIELD_PAIR, FIELD_PAIR, FIELD_PAIR
};
#undef FIELD_PAIR

enum { DOT_BLOCK = 256 };

typedef bool (*dot_sum_fn)(const uint8_t *, size_t, const int32_t *, int32_t *);

static inline bool dot_rows(const uint8_t *packed, size_t rows, size_t k,
                            const int8_t *x, int32_t *out, size_t width,
                            dot_sum_fn add)
{
    if (!valid_matrix(packed, rows, k, x, out))
        return false;
    size_t stride = row_bytes(k);
    for (size_t start = 0; start < stride; start += DOT_BLOCK) {
        /* Each lane consumes one byte. Transpose the activations once per
         * block so all five operand loads are contiguous in the row loop. */
        int32_t planes[5 * DOT_BLOCK];
        size_t count = stride - start < DOT_BLOCK ? stride - start : DOT_BLOCK;
        size_t full = count - count % width;
        for (size_t i = 0; i < count; ++i) {
            size_t pos = 5 * (start + i);
            for (size_t t = 0; t < 5; ++t)
                planes[t * DOT_BLOCK + i] = pos + t < k ? x[pos + t] : 0;
        }
        if (count != full)
            for (size_t t = 0; t < 5; ++t)
                for (size_t i = count; i < full + width; ++i)
                    planes[t * DOT_BLOCK + i] = 0;

        for (size_t r = 0; r < rows; ++r) {
            const uint8_t *row = packed + r * stride + start;
            int32_t sum = start == 0 ? 0 : out[r];
            if (!add(row, full, planes, &sum))
                return false;
            if (count != full) {
                uint8_t tail[16] = {0};
                memcpy(tail, row + full, count - full);
                if (!add(tail, width, planes + full, &sum))
                    return false;
            }
            out[r] = sum;
        }
    }
    return true;
}

#endif
