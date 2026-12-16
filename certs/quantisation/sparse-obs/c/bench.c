#define _POSIX_C_SOURCE 200809L
#include "spmv.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum method { DENSE, SPARSE, DENSE_SIMD, SPARSE_SIMD, METHODS };
enum { TRIALS = 5 };
static const char *const names[METHODS] = {
    "dense_scalar", "sparse_scalar", "dense_avx512f", "sparse_avx512f"
};

/* Exercise every possible support and byte, including the padding rule. */
static bool boundaries(void)
{
    uint8_t byte;
    int16_t dense[8], vals[4] = {1, -2, 3, -4};
    for (unsigned b = 0; b < 256; ++b) {
        byte = (uint8_t)b;
        bool lo = (b & 3) < ((b >> 2) & 3);
        bool hi = ((b >> 4) & 3) < (b >> 6);
        if (s24_unpack(1, 8, &byte, vals, dense) != (lo && hi) ||
            s24_unpack(1, 4, &byte, vals, dense) != (lo && b < 16))
            return false;
    }
    byte = 4;
    vals[0] = 0;
    if (s24_unpack(1, 4, &byte, vals, dense))
        return false;
    vals[0] = 1;
    vals[1] = 0;
    if (s24_unpack(1, 4, &byte, vals, dense))
        return false;
    for (unsigned mask = 0; mask < 16; ++mask) {
        unsigned n = 0;
        for (unsigned j = 0; j < 4; ++j) {
            dense[j] = (int16_t)((mask >> j) & 1);
            n += dense[j] != 0;
        }
        if (s24_pack(1, 4, dense, &byte, vals) != (n == 2))
            return false;
    }
    return !s24_pack(1, 0, dense, &byte, vals) &&
           !s24_pack(0, 4, dense, &byte, vals) &&
           !s24_pack(1, 7, dense, &byte, vals) &&
           !s24_pack(SIZE_MAX, 4, dense, &byte, vals) &&
           !s24_pack(1, (size_t)INT32_MAX + 1, dense, &byte, vals);
}

static uint32_t next_word(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

static int16_t sample(uint32_t *s)
{
    return (int16_t)((int32_t)(next_word(s) >> 16) - 32768);
}

struct problem {
    size_t m, k;
    uint8_t *meta;
    int16_t *vals, *dense, *x;
    int64_t *y, *reference;
};

static bool prepare(struct problem p, int16_t *original, bool extremes)
{
    static const unsigned pair[6][2] = {
        {0,1}, {0,2}, {0,3}, {1,2}, {1,3}, {2,3}
    };
    size_t n = p.m * p.k;
    uint32_t state = 2026;
    for (size_t j = 0; j < p.k; ++j)
        p.x[j] = extremes ? INT16_MIN : sample(&state);
    for (size_t g = 0; g < n / 4; ++g) {
        const unsigned *where = pair[next_word(&state) % 6];
        for (size_t a = 0; a < 2; ++a) {
            int16_t v = sample(&state);
            if (extremes)
                v = (4*g / p.k) % 2 == 0 ? INT16_MIN : INT16_MAX;
            original[4*g + where[a]] = v == 0 ? 1 : v;
        }
    }
    if (!s24_pack(p.m, p.k, original, p.meta, p.vals) ||
        !s24_unpack(p.m, p.k, p.meta, p.vals, p.dense) ||
        memcmp(original, p.dense, n * sizeof(*original)) != 0)
        return false;

    /* Independent dense reference, including the known zeros. */
    for (size_t r = 0; r < p.m; ++r) {
        __int128 acc = 0;
        for (size_t i = 0; i < p.k; ++i)
            acc += (__int128)p.dense[r*p.k + i] * p.x[i];
        if (acc < INT64_MIN || acc > INT64_MAX)
            return false;
        p.reference[r] = (int64_t)acc;
    }
    return true;
}

static uint64_t now_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static bool run(struct problem p, enum method which, uint64_t *duration)
{
    /* Poison every result in case a kernel leaves rows unwritten. */
    memset(p.y, 0x55, p.m * sizeof(*p.y));
    bool scalar = which == DENSE || which == SPARSE;
    uint64_t start = duration ? now_ns() : 0;
    bool ok = which == DENSE || which == DENSE_SIMD
        ? s24_dense(p.m, p.k, p.dense, p.x, p.y, scalar)
        : s24_spmv(p.m, p.k, p.meta, p.vals, p.x, p.y, scalar);
    if (duration) {
        *duration = now_ns() - start;
        if (!*duration)
            return false;
    }
    if (!ok || memcmp(p.reference, p.y, p.m * sizeof(*p.y)) != 0) {
        fprintf(stderr, "%s failed at %zu x %zu\n", names[which], p.m, p.k);
        return false;
    }
    return true;
}

static void ratio(uint64_t a, uint64_t b)
{
    uint64_t milli = (uint64_t)(((unsigned __int128)a * 1000 + b/2) / b);
    printf("%" PRIu64 ".%03" PRIu64, milli / 1000, milli % 1000);
}

static bool measure(struct problem p, int methods)
{
    uint64_t times[METHODS][TRIALS], med[METHODS];
    for (int t = 0; t < TRIALS; ++t) {
        for (int i = 0; i < methods; ++i) {
            int which = (i + t) % methods;
            if (!run(p, which, &times[which][t]))
                return false;
        }
    }
    for (int i = 0; i < methods; ++i) {
        uint64_t *samples = times[i];
        printf("m=%zu k=%zu kernel=%s ns=", p.m, p.k, names[i]);
        for (int t = 0; t < TRIALS; ++t) {
            printf("%s%" PRIu64, t ? "," : "", samples[t]);
            for (int j = t; j > 0 && samples[j-1] > samples[j]; --j) {
                uint64_t tmp = samples[j];
                samples[j] = samples[j-1];
                samples[j-1] = tmp;
            }
        }
        med[i] = samples[TRIALS/2];
        uint64_t bytes = p.m * (i == DENSE || i == DENSE_SIMD
                              ? 2*p.k : p.k + (p.k+7)/8);
        printf(" median_ns=%" PRIu64 " matrix_GB/s=", med[i]);
        ratio(bytes, med[i]);
        putchar('\n');
    }
    if (methods == METHODS) {
        printf("m=%zu k=%zu sparse_avx512f_speedup", p.m, p.k);
        for (int i = 0; i < SPARSE_SIMD; ++i) {
            printf(" vs_%s=", names[i]);
            ratio(med[i], med[SPARSE_SIMD]);
        }
        putchar('\n');
    }
    return true;
}

/* All dimensions below are test constants bounded by 4096. */
static bool check_case(size_t m, size_t k, bool extremes, int methods, bool timing)
{
    int16_t *original = calloc(m * k, sizeof(*original));
    struct problem p = {
        .m = m, .k = k,
        .meta = malloc(m * ((k + 7)/8)),
        .vals = malloc(m * (k/2) * sizeof(*p.vals)),
        .dense = malloc(m * k * sizeof(*p.dense)),
        .x = malloc(k * sizeof(*p.x)),
        .y = malloc(m * sizeof(*p.y)),
        .reference = malloc(m * sizeof(*p.reference))
    };
    bool ok = original && p.meta && p.vals && p.dense && p.x && p.y && p.reference &&
              prepare(p, original, extremes);
    free(original);
    for (int i = 0; ok && i < methods; ++i)
        ok = run(p, i, NULL);
    if (ok && timing)
        ok = measure(p, methods);
    free(p.meta);
    free(p.vals);
    free(p.dense);
    free(p.x);
    free(p.y);
    free(p.reference);
    return ok;
}

int main(int argc, char **argv)
{
    bool scalar = false, timing = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--scalar") == 0)
            scalar = true;
        else if (strcmp(argv[i], "--check") == 0)
            timing = false;
        else {
            fprintf(stderr, "usage: %s [--scalar] [--check]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }
    int methods = !scalar && s24_avx512f() ? METHODS : 2;
    printf("avx512f=%d forced_scalar=%d kernels=%d\n", s24_avx512f(), scalar, methods);
    if (!boundaries()) {
        fputs("format boundary check failed\n", stderr);
        return EXIT_FAILURE;
    }
    for (size_t k = 4; k <= 64; k += 4) {
        if (!check_case(3, k, false, methods, false) ||
            !check_case(3, k, true, methods, false))
            return EXIT_FAILURE;
    }
    for (size_t d = 1024; d <= 4096; d *= 2) {
        if (!check_case(d, d, false, methods, timing))
            return EXIT_FAILURE;
        printf("m=%zu k=%zu roundtrip=ok bit_mismatches=0\n", d, d);
    }
    puts("format=ok small_cases=32 square_cases=3 bit_mismatches=0");
    return EXIT_SUCCESS;
}
