/* Exercise the public API with exact-size allocations under sanitizers. */
#include "dot.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned calls;

static void check_status(int actual, int expected, int line)
{
    ++calls;
    if (actual != expected) {
        fprintf(stderr, "call %u at line %d returned %d, expected %d\n",
                calls, line, actual, expected);
        exit(EXIT_FAILURE);
    }
}

#define EXPECT(status, ...) check_status(mx_dot(__VA_ARGS__), status, __LINE__)

static void *allocate(size_t bytes)
{
    void *p = malloc(bytes);
    if (!p) {
        fputs("allocation failed\n", stderr);
        exit(EXIT_FAILURE);
    }
    return p;
}

static void check_length(int fmt, size_t n)
{
    int packed = fmt == MX_E2M1;
    size_t bytes = packed ? (n + 1) / 2 : n;
    size_t blocks = (n + 31) / 32;
    uint8_t *a = allocate(bytes), *b = allocate(bytes);
    uint8_t *sa = allocate(blocks), *sb = allocate(blocks);
    int64_t *mant = allocate(blocks * sizeof *mant);
    int16_t *exp = allocate(blocks * sizeof *exp);
    int64_t *ref = allocate(blocks * sizeof *ref);
    int16_t *power = allocate(blocks * sizeof *power);

    for (size_t k = 0; k < blocks; ++k)
        sa[k] = sb[k] = k % 2 ? 254 : 0;
    for (size_t i = 0; i < bytes; ++i) {
        a[i] = (uint8_t)(37 * i + n);
        b[i] = (uint8_t)(83 * i + 3 * n);
        if (!packed) {
            if ((a[i] & 127) == 127)
                --a[i];
            if ((b[i] & 127) == 127)
                --b[i];
        }
    }
    EXPECT(MX_OK, fmt, MX_SCALAR, n, a, sa, b, sb, ref, power);
    if (packed && n % 2)
        a[bytes - 1] ^= 0xf0;  /* Unused padding must not affect any result. */
    for (int isa = MX_SCALAR; isa <= MX_AUTO; ++isa) {
        if (!mx_supported(isa))
            continue;
        memset(mant, 0x55, blocks * sizeof *mant);
        memset(exp, 0x55, blocks * sizeof *exp);
        EXPECT(MX_OK, fmt, isa, n, a, sa, b, sb, mant, exp);
        if (memcmp(ref, mant, blocks * sizeof *ref) ||
            memcmp(power, exp, blocks * sizeof *power)) {
            fprintf(stderr, "parity failure fmt=%d isa=%d n=%zu\n", fmt, isa, n);
            exit(EXIT_FAILURE);
        }
    }

    /* Known negative extreme, including a possible last partial block. */
    memset(a, packed ? 0x77 : 0x7e, bytes);
    memset(b, packed ? 0xff : 0xfe, bytes);
    int64_t peak = packed ? 12 : 448 * 512;
    for (int isa = MX_SCALAR; isa <= MX_AUTO; ++isa) {
        if (!mx_supported(isa))
            continue;
        EXPECT(MX_OK, fmt, isa, n, a, sa, b, sb, mant, exp);
        for (size_t k = 0; k < blocks; ++k) {
            size_t count = n - 32 * k;
            if (count > 32)
                count = 32;
            if (mant[k] != -peak * peak * (int64_t)count ||
                exp[k] != (k % 2 ? 254 : -254) - (packed ? 2 : 18)) {
                fprintf(stderr, "extreme failure fmt=%d isa=%d n=%zu block=%zu\n",
                        fmt, isa, n, k);
                exit(EXIT_FAILURE);
            }
        }
    }
    free(power);
    free(ref);
    free(exp);
    free(mant);
    free(sb);
    free(sa);
    free(b);
    free(a);
}

static void check_arguments(int fmt, int isa)
{
    /* Two full blocks and a tail with unaligned payloads. */
    enum { N = 95, BLOCKS = 3 };
    uint8_t left[N + 1] = {0}, right[N + 1] = {0};
    uint8_t *a = left + 1, *b = right + 1;
    uint8_t sa[BLOCKS] = {0}, sb[BLOCKS] = {0};
    int64_t mant[BLOCKS];
    int16_t exp[BLOCKS];
    if (!mx_supported(isa)) {
        EXPECT(MX_UNAVAILABLE, fmt, isa, N, a, sa, b, sb, mant, exp);
        return;
    }
    EXPECT(MX_OK, fmt, isa, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    EXPECT(MX_OK, fmt, isa, N, a, sa, b, sb, mant, exp);
    EXPECT(MX_INVALID, fmt, isa, SIZE_MAX, NULL, NULL, NULL, NULL, NULL, NULL);
    EXPECT(MX_INVALID, fmt, isa, 1, NULL, sa, b, sb, mant, exp);
    EXPECT(MX_INVALID, fmt, isa, 1, a, NULL, b, sb, mant, exp);
    EXPECT(MX_INVALID, fmt, isa, 1, a, sa, NULL, sb, mant, exp);
    EXPECT(MX_INVALID, fmt, isa, 1, a, sa, b, NULL, mant, exp);
    EXPECT(MX_INVALID, fmt, isa, 1, a, sa, b, sb, NULL, exp);
    EXPECT(MX_INVALID, fmt, isa, 1, a, sa, b, sb, mant, NULL);
    for (int side = 0; side < 2; ++side) {
        uint8_t *scale = side ? sb : sa;
        for (int i = 0; i < BLOCKS; ++i) {
            scale[i] = 255;
            EXPECT(MX_INVALID, fmt, isa, N, a, sa, b, sb, mant, exp);
            scale[i] = 0;
        }
        if (fmt == MX_E4M3) {
            uint8_t *payload = side ? b : a;
            for (int i = 0; i < N; ++i) {
                payload[i] = 0x7f;
                EXPECT(MX_INVALID, fmt, isa, N, a, sa, b, sb, mant, exp);
                payload[i] = 0xff;
                EXPECT(MX_INVALID, fmt, isa, N, a, sa, b, sb, mant, exp);
                payload[i] = 0;
            }
        }
    }
}

/* A null reference requests rejection with the output left untouched. */
static void reduction(size_t n, const int64_t *mant, const int16_t *exp,
                      const uint64_t *reference)
{
    uint64_t out[MX_SUM_LIMBS], poison[MX_SUM_LIMBS];
    memset(poison, 0x55, sizeof poison);
    memcpy(out, poison, sizeof out);
    check_status(mx_reduce(n, mant, exp, out), reference ? MX_OK : MX_INVALID, __LINE__);
    if (memcmp(out, reference ? reference : poison, sizeof out)) {
        fprintf(stderr, "wrong reduction at call %u\n", calls);
        exit(EXIT_FAILURE);
    }
}

static void check_reductions(void)
{
    const uint64_t zero[MX_SUM_LIMBS] = {0};
    const int64_t limit = INT64_C(1) << 41;
    const int64_t invalid[] = {-limit, limit, INT64_MIN, INT64_MAX};
    int64_t m[2] = {1, 1};
    int16_t e[2] = {0, 0};
    reduction(0, NULL, NULL, zero);
    check_status(mx_reduce(0, NULL, NULL, NULL), MX_INVALID, __LINE__);
    reduction(1, NULL, e, NULL);
    reduction(1, m, NULL, NULL);
    reduction(SIZE_MAX, m, e, NULL);
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; ++i) {
        m[1] = invalid[i];
        reduction(2, m, e, NULL);
    }
    m[1] = 1;
    e[1] = -273;
    reduction(2, m, e, NULL);
    e[1] = 253;
    reduction(2, m, e, NULL);

    /* Check split significands, cancellation across limbs and sign
       extension at every legal shift, including multiples of 64. */
    for (int shift = 0; shift <= 524; ++shift) {
        uint64_t ref[MX_SUM_LIMBS] = {0};
        e[0] = e[1] = (int16_t)(shift - 272);
        m[0] = 1 + (INT64_C(1) << 40);
        m[1] = -m[0];
        ref[shift / 64] = UINT64_C(1) << (shift % 64);
        ref[(shift + 40) / 64] |= UINT64_C(1) << ((shift + 40) % 64);
        reduction(1, m, e, ref);
        reduction(2, m, e, zero);
        m[0] = -1;
        ref[shift / 64] = UINT64_MAX << (shift % 64);
        for (int i = shift / 64 + 1; i < MX_SUM_LIMBS; ++i)
            ref[i] = UINT64_MAX;
        reduction(1, m, e, ref);
    }

    /* 4096 * 2^(40 + 252 + 272) = 2^576 reaches the highest limb. */
    int64_t powers[4096];
    int16_t scales[4096];
    for (int i = 0; i < 4096; ++i) {
        powers[i] = INT64_C(1) << 40;
        scales[i] = 252;
    }
    const uint64_t high[MX_SUM_LIMBS] = {[9] = 1};
    reduction(4096, powers, scales, high);
}

int main(void)
{
    if (!mx_supported(MX_SCALAR) || !mx_supported(MX_AUTO) ||
        mx_supported(-1) || mx_supported(MX_AUTO + 1)) {
        fputs("invalid ISA support flags\n", stderr);
        return EXIT_FAILURE;
    }
    EXPECT(MX_INVALID, 6, MX_AUTO, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    EXPECT(MX_INVALID, MX_E2M1, -1, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    EXPECT(MX_INVALID, MX_E4M3, MX_AUTO + 1, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    const int formats[] = {MX_E2M1, MX_E4M3};
    for (size_t i = 0; i < sizeof formats / sizeof formats[0]; ++i) {
        for (int isa = MX_SCALAR; isa <= MX_AUTO; ++isa)
            check_arguments(formats[i], isa);
        for (size_t n = 1; n <= 96; ++n)
            check_length(formats[i], n);
        check_length(formats[i], 4097);
    }
    unsigned dots = calls;
    check_reductions();
    printf("native checks passed for %u dot calls and %u reductions\n", dots, calls - dots);
    return EXIT_SUCCESS;
}
