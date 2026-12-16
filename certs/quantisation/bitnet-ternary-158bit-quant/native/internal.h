#ifndef TERNARY_INTERNAL_H
#define TERNARY_INTERNAL_H

#include "ternary.h"

static inline size_t row_bytes(size_t k)
{
    return (k + 4) / 5;
}

static inline bool valid_padding(const uint8_t *row, size_t k)
{
    static const unsigned power[] = {1, 3, 9, 27, 81};
    if (k % 5 == 0)
        return true;
    /* Fixed upper digits 11...1 leave exactly 3^(k mod 5) valid bytes. */
    unsigned span = power[k % 5];
    unsigned base = (243 - span) / 2;
    unsigned code = row[k / 5];
    return code >= base && code < base + span;
}

static inline bool valid_row(const uint8_t *packed, size_t k, const int8_t *trits)
{
    return packed && trits && k && k <= TERNARY_MAX_K && valid_padding(packed, k);
}

static inline bool valid_matrix(const uint8_t *packed, size_t rows, size_t k,
                                const int8_t *x, const int32_t *out)
{
    if (!packed || !x || !out || !k || k > TERNARY_MAX_K || !rows ||
        rows > SIZE_MAX / row_bytes(k) || rows > SIZE_MAX / sizeof(*out))
        return false;
    for (size_t i = 0; i < k; ++i)
        if (x[i] == INT8_MIN)
            return false;
    if (k % 5)
        for (size_t r = 0; r < rows; ++r)
            if (!valid_padding(packed + r * row_bytes(k), k))
                return false;
    return true;
}

/* A complete table for a single byte's four low digits. Each added trit
 * extends the existing sums in place with the choices -x, 0 and +x. */
static inline void build_lut(int32_t *table, const int8_t *x, size_t available)
{
    table[0] = 0;
    size_t span = 1;
    for (size_t t = 0; t < 4; ++t, span *= 3) {
        int32_t value = t < available ? x[t] : 0;
        for (size_t i = 0; i < span; ++i) {
            table[i + 2 * span] = table[i] + value;
            table[i + span] = table[i];
            table[i] -= value;
        }
    }
}

typedef bool (*lut_sum_fn)(const uint8_t *, size_t, const int32_t *,
                           const int32_t *, int32_t *);

static inline bool lut_sum(const uint8_t *codes, size_t count, const int32_t *table,
                           const int32_t *fifth, int32_t *sum)
{
    for (size_t i = 0; i < count; ++i) {
        unsigned code = codes[i];
        if (code >= 243)
            return false;
        *sum += table[81 * i + code % 81];
        if (code < 81)
            *sum -= fifth[i];
        else if (code >= 162)
            *sum += fifth[i];
    }
    return true;
}

/* Reuse a bounded set of tables over all rows before moving right. */
static inline bool lookup_rows(const uint8_t *packed, size_t rows, size_t k,
                               const int8_t *x, int32_t *out, lut_sum_fn add)
{
    enum { BLOCK = 64 };
    int32_t table[BLOCK * 81], fifth[BLOCK];
    if (!valid_matrix(packed, rows, k, x, out))
        return false;
    size_t stride = row_bytes(k);
    for (size_t start = 0; start < stride; start += BLOCK) {
        size_t count = stride - start < BLOCK ? stride - start : BLOCK;
        for (size_t i = 0; i < count; ++i) {
            size_t pos = 5 * (start + i);
            build_lut(table + 81 * i, x + pos, k - pos);
            fifth[i] = pos + 4 < k ? x[pos + 4] : 0;
        }
        for (size_t r = 0; r < rows; ++r) {
            int32_t sum = start == 0 ? 0 : out[r];
            if (!add(packed + r * stride + start, count, table, fifth, &sum))
                return false;
            out[r] = sum;
        }
    }
    return true;
}

#endif
