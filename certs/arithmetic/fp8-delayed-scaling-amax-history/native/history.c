#include "history.h"

#include <inttypes.h>
#include <stdint.h>

enum { MAX_WINDOW = 256, MAX_AMAX = 1 << 20, MAX_LENGTH = 1 << 16 };

static int words(FILE *stream, uint32_t *out, size_t count)
{
    unsigned char bytes[8 * 4];
    if (count > sizeof bytes / 4 || fread(bytes, 4, count, stream) != count)
        return 0;
    for (size_t i = 0; i < count; ++i) {
        const unsigned char *p = bytes + 4 * i;
        out[i] = (uint32_t)p[0] | (uint32_t)p[1] << 8 |
                 (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
    }
    return 1;
}

static uint64_t gcd(uint64_t a, uint64_t b)
{
    while (b != 0) {
        uint64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

/* Measure magnitudes in units of the least subnormal. Continue the grid
   by one hypothetical point, 480 or 65536, for the last rounding cell. */
static uint64_t units(uint32_t code, unsigned fraction_bits)
{
    unsigned exponent = code >> fraction_bits;
    uint32_t one = 1u << fraction_bits;
    uint64_t significand = one + (code & (one - 1));
    return exponent == 0 ? code : significand << (exponent - 1);
}

static uint32_t round_code(uint32_t fmt, uint64_t numerator, uint64_t denominator)
{
    unsigned bits = fmt ? 2 : 3;
    uint32_t lo = 0, hi = fmt ? 0x7c : 0x7f;
    /* The numerator is below 2^36. Both maxima are multiples of 64,
       so the reduced denominator is at most 2^26 even at margin 12.
       Each grid coordinate is at most 2^32. Both products fit in 64 bits. */
    uint64_t twice = numerator << (fmt ? 17 : 10);
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        uint64_t boundary = (units(mid, bits) + units(mid + 1, bits)) * denominator;
        if (twice > boundary || (twice == boundary && (mid & 1u)))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* Every FP8 midpoint and maximum is exactly representable with an even
   binary32 significand. Truncating and setting a sticky low bit keeps an
   inexact result strictly on its original side of all these boundaries.
   Exact ties remain exact. All nonzero ratios are in [2^-26, 2^36).
   Normalising keeps the numerator below 2^36, leaving room for 23 bits. */
static uint32_t round_to_odd(uint64_t num, uint64_t den, uint32_t sign)
{
    if (num == 0)
        return sign << 31;
    uint32_t exponent = 127;
    while (num < den) {
        num <<= 1;
        --exponent;
    }
    while (num >= den * 2) {
        den <<= 1;
        ++exponent;
    }
    uint64_t shifted = num << 23;
    uint32_t significand = (uint32_t)(shifted / den);
    if (shifted % den != 0)
        significand |= 1u;
    return (sign << 31) | (exponent << 23) | (significand & 0x7fffff);
}

static const char *verify_trace(FILE *stream, uint32_t *step)
{
    uint32_t header[5];
    if (!words(stream, header, 5))
        return "truncated trace header";
    uint32_t fmt = header[0], margin = header[1], window = header[2];
    uint32_t length = header[3], seed = header[4];
    if (fmt > 1 || margin > 12 || window == 0 || window > MAX_WINDOW ||
        length == 0 || length > MAX_LENGTH || seed == 0 || seed > MAX_AMAX)
        return "invalid trace parameters";

    uint32_t ring[MAX_WINDOW], cursor = 0;
    for (uint32_t i = 0; i < window; ++i)
        ring[i] = seed;
    uint32_t limit = fmt ? 57344 : 448;
    uint32_t last = fmt ? 0x7b : 0x7e;
    enum { BATCH = 256 };
    uint32_t input[BATCH], sat[BATCH], nonsat[BATCH];
    size_t count = 0;
    for (*step = 0; *step < length; ++*step) {
        uint32_t record[8];
        if (!words(stream, record, 8))
            return "truncated record";
        uint32_t amax = record[0], magnitude = record[1], sign = record[2];
        if (amax > MAX_AMAX || magnitude > amax || sign > 1)
            return "invalid sample";

        uint32_t peak = 0;
        for (uint32_t i = 0; i < window; ++i)
            if (ring[i] > peak)
                peak = ring[i];
        if (record[3] != peak)
            return "wrong delayed maximum";
        uint64_t num = peak ? limit : 1;
        uint64_t den = peak ? (uint64_t)peak << margin : 1;
        uint64_t divisor = gcd(num, den);
        num /= divisor;
        den /= divisor;
        if (record[4] != num || record[5] != den)
            return "wrong reduced scale";

        uint64_t scaled = magnitude * num;
        uint32_t code = round_code(fmt, scaled, den);
        uint32_t flags = sign << 7;
        if (scaled > limit * den)
            flags |= 0x100;
        if (code > last)
            flags |= 0x200;
        if (magnitude != 0 && code == 0)
            flags |= 0x400;
        if (record[6] != (flags | (code > last ? last : code)))
            return "wrong saturating result";
        if (record[7] != (flags | code))
            return "wrong non-saturating result";

        input[count] = round_to_odd(scaled, den, sign);
        sat[count] = record[6];
        nonsat[count] = record[7];
        ++count;
        if (count == BATCH || *step + 1 == length) {
            if (!verify_batch(input, sat, count, fmt, 1) ||
                !verify_batch(input, nonsat, count, fmt, 0))
                return "history batch disagreement";
            count = 0;
        }

        ring[cursor] = amax;
        cursor = (cursor + 1) % window;
    }
    return NULL;
}

int verify_history(FILE *stream)
{
    uint32_t header[2];
    if (!stream || !words(stream, header, 2) || header[0] != 0x48535431 ||
        header[1] == 0) {
        fputs("invalid history header\n", stderr);
        return 0;
    }
    for (uint32_t trace = 0; trace < header[1]; ++trace) {
        uint32_t step = 0;
        const char *error = verify_trace(stream, &step);
        if (error) {
            fprintf(stderr, "history trace %" PRIu32 " step %" PRIu32 " %s\n",
                    trace, step, error);
            return 0;
        }
    }
    if (fgetc(stream) != EOF || ferror(stream)) {
        fputs("history has trailing data or a read error\n", stderr);
        return 0;
    }
    return 1;
}
