#include "nm24.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))
enum { DENSE = -1 };
static const char *const names[] = {"auto", "scalar", "avx2", "avx512f"};

struct fixture {
    size_t m, k, n, width;
    uint8_t *meta;
    void *a, *values, *b;
    int64_t *reference, *out;
};

static void check(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static uint32_t sample(void)
{
    static uint32_t state = UINT32_C(0x640fa3bc);
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void store(void *buffer, size_t i, size_t width, int32_t value)
{
    if (width == 1)
        ((int8_t *)buffer)[i] = (int8_t)value;
    else
        ((int16_t *)buffer)[i] = (int16_t)value;
}

static int32_t element(size_t width, int extreme)
{
    int32_t limit = width == 1 ? 128 : 32768;
    return extreme ? -limit : (int32_t)(sample() % (2 * limit)) - limit;
}

static struct fixture make_case(size_t m, size_t k, size_t n, size_t width, int extreme)
{
    static const unsigned pairs[][2] = {{0,1}, {0,2}, {0,3}, {1,2}, {1,3}, {2,3}};
    size_t stride = (k + 7) / 8;
    struct fixture f = {
        m, k, n, width, calloc(m * stride, 1), calloc(m * k, width),
        malloc(m * k / 2 * width), malloc(k * n * width),
        malloc(m * n * sizeof(int64_t)), malloc(m * n * sizeof(int64_t))
    };
    check(f.meta && f.a && f.values && f.b && f.reference && f.out, "allocation");
    for (size_t i = 0; i < m; ++i) {
        for (size_t g = 0; g < k / 4; ++g) {
            const unsigned *pair = pairs[sample() % LENGTH(pairs)];
            for (size_t t = 0; t < 2; ++t) {
                int32_t value = element(width, extreme);
                store(f.a, i*k + 4*g + pair[t], width, value);
                store(f.values, i*k/2 + 2*g + t, width, value);
                f.meta[i*stride + g/2] |= pair[t] << (4 * (g%2) + 2*t);
            }
        }
    }
    for (size_t i = 0; i < k * n; ++i)
        store(f.b, i, width, element(width, extreme));
    return f;
}

static void dispose(struct fixture f)
{
    free(f.meta);
    free(f.a);
    free(f.values);
    free(f.b);
    free(f.reference);
    free(f.out);
}

static void run(struct fixture f, int isa)
{
    int result;
    if (isa == DENSE) {
        result = f.width == 1
            ? nm24_dense_i8(f.m, f.k, f.n, f.a, f.b, f.reference)
            : nm24_dense_i16(f.m, f.k, f.n, f.a, f.b, f.reference);
    } else {
        result = f.width == 1
            ? nm24_i8(isa, f.m, f.k, f.n, f.meta, f.values, f.b, f.out)
            : nm24_i16(isa, f.m, f.k, f.n, f.meta, f.values, f.b, f.out);
    }
    check(result == NM24_OK, "kernel returned error");
}

static void compare(struct fixture f, int isa)
{
    for (size_t i = 0; i < f.m * f.n; ++i) {
        if (f.out[i] != f.reference[i]) {
            fprintf(stderr,
                    "FAIL %s i%zu %zux%zux%zu output[%zu] got %" PRId64 " want %" PRId64 "\n",
                    names[isa], f.width*8, f.m, f.k, f.n, i, f.out[i], f.reference[i]);
            exit(EXIT_FAILURE);
        }
    }
}

static size_t verify(struct fixture f, int extreme)
{
    run(f, DENSE);
    if (extreme) {
        int64_t min = element(f.width, 1);
        for (size_t i = 0; i < f.m * f.n; ++i)
            check(f.reference[i] == min * min * (int64_t)(f.k / 2), "extreme product");
    }
    size_t paths = 0;
    for (int isa = NM24_AUTO; isa <= NM24_AVX512F; ++isa) {
        if (nm24_available(isa)) {
            for (size_t i = 0; i < f.m * f.n; ++i)
                f.out[i] = ~f.reference[i];
            run(f, isa);
            compare(f, isa);
            ++paths;
        }
    }
    dispose(f);
    return paths;
}

static int legal(unsigned x)
{
    return x == 4 || x == 8 || x == 9 || x == 12 || x == 13 || x == 14;
}

static void check_arguments(void)
{
    uint8_t meta[2] = {4, 4};
    int16_t values[4] = {1, 1, 1, 1};
    int16_t b[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t out[2] = {-1, -1};
    check(nm24_available(NM24_AUTO) && nm24_available(NM24_SCALAR), "baseline unavailable");
    for (int isa = NM24_AUTO - 1; isa <= NM24_AVX512F + 1; ++isa) {
        if (!nm24_available(isa)) {
            int expected = isa == NM24_AVX2 || isa == NM24_AVX512F
                         ? NM24_UNSUPPORTED : NM24_INVALID;
            check(nm24_i16(isa, 1, 4, 1, meta, values, b, out) == expected, "ISA status");
        }
    }
    check(nm24_i16(0, 0, 4, 1, meta, values, b, out) == NM24_INVALID, "zero rows");
    check(nm24_i16(0, 1, 0, 1, meta, values, b, out) == NM24_INVALID, "zero inner size");
    check(nm24_i16(0, 1, 4, 0, meta, values, b, out) == NM24_INVALID, "zero columns");
    check(nm24_i16(0, 1, 5, 1, meta, values, b, out) == NM24_INVALID, "partial group");
    check(nm24_i16(0, SIZE_MAX, 4, 1, meta, values, b, out) == NM24_INVALID, "row overflow");
    check(nm24_i16(0, 1, 4, SIZE_MAX, meta, values, b, out) == NM24_INVALID, "column overflow");
    check(nm24_i16(0, 1, SIZE_MAX - 3, 1, meta, values, b, out) == NM24_INVALID, "inner overflow");
#if SIZE_MAX > UINT32_MAX
    check(nm24_i16(0, 1, UINT64_C(1) << 33, 1, meta, values, b, out) == NM24_INVALID, "sum overflow");
#endif
    check(nm24_i16(0, 1, 4, 1, NULL, values, b, out) == NM24_INVALID, "null metadata");
    check(nm24_i16(0, 1, 4, 1, meta, NULL, b, out) == NM24_INVALID, "null values");
    check(nm24_i16(0, 1, 4, 1, meta, values, NULL, out) == NM24_INVALID, "null RHS");
    check(nm24_i16(0, 1, 4, 1, meta, values, b, NULL) == NM24_INVALID, "null output");
    check(nm24_dense_i16(1, 4, 1, NULL, b, out) == NM24_INVALID, "null dense A");
    check(nm24_dense_i16(1, 3, 1, values, b, out) == NM24_INVALID, "dense shape");
    check(out[0] == -1 && out[1] == -1, "writes on error");

    for (unsigned x = 0; x < 256; ++x) {
        meta[1] = (uint8_t)x;
        out[0] = out[1] = -1;
        int rc = nm24_i16(0, 2, 4, 1, meta, values, b, out);
        check(rc == (legal(x) ? NM24_OK : NM24_INVALID), "padding or single group");
        check(out[0] == (legal(x) ? 2 : -1) && out[1] == out[0], "atomic rejection");
        int ok = legal(x & 15) && legal(x >> 4);
        out[0] = -1;
        rc = nm24_i16(0, 1, 8, 1, &meta[1], values, b, out);
        check(rc == (ok ? NM24_OK : NM24_INVALID), "paired groups");
        check(out[0] == (ok ? 4 : -1), "metadata result");
    }
}

static void self_test(void)
{
    static const size_t groups[] = {1,2,3,4,5,6,7,8,9,15,16,17,63,64,65,127};
    static const size_t cols[] = {1,2,3,4,5,7,8,9,15,16,17,31,32,33,64,65};
    size_t cases = 0, paths = 0;
    check_arguments();
    for (size_t width = 1; width <= 2; ++width) {
        for (size_t g = 0; g < LENGTH(groups); ++g) {
            for (size_t j = 0; j < LENGTH(cols); ++j) {
                paths += verify(make_case(g%5 + 1, 4 * groups[g], cols[j], width, 0), 0);
                ++cases;
            }
        }
        /* Even the byte case exceeds 32 bits. Exercise both vector kernels. */
        for (size_t n = 1; n <= 33; n += 32) {
            paths += verify(make_case(1, width == 1 ? 262148 : 260, n, width, 1), 1);
            ++cases;
        }
    }
    printf("native matrices=%zu path_comparisons=%zu metadata_cases=512 max_bit_error=0\n",
           cases, paths);
}

static double timed(struct fixture f, int isa, size_t count)
{
    clock_t before = clock();
    for (size_t i = 0; i < count; ++i)
        run(f, isa);
    clock_t after = clock();
    check(before != (clock_t)-1 && after != (clock_t)-1 && after >= before, "CPU clock");
    return (double)(after - before) / CLOCKS_PER_SEC;
}

static double benchmark(struct fixture f, int isa)
{
    size_t count = 1;
    while (timed(f, isa, count) < 0.01) {
        check(count < 1048576, "CPU clock resolution");
        count *= 2;
    }
    double times[5];
    for (size_t i = 0; i < LENGTH(times); ++i) {
        double elapsed = timed(f, isa, count) / count;
        size_t j = i;
        while (j && elapsed < times[j-1]) {
            times[j] = times[j-1];
            --j;
        }
        times[j] = elapsed;
    }
    if (isa != DENSE)
        compare(f, isa);
    return times[LENGTH(times)/2];
}

static void report(struct fixture f)
{
    double dense = benchmark(f, DENSE);
    double scalar = 0;
    for (int isa = NM24_SCALAR; isa <= NM24_AVX512F; ++isa) {
        if (!nm24_available(isa))
            continue;
        double elapsed = benchmark(f, isa);
        if (isa == NM24_SCALAR)
            scalar = elapsed;
        double gmac = (double)f.m * (f.k/2) * f.n / elapsed / 1e9;
        printf("i%zu %zux%zux%zu %-7s %8.2f us %6.2f GMAC/s %5.2fx scalar %5.2fx dense\n",
               f.width*8, f.m, f.k, f.n, names[isa], elapsed*1e6,
               gmac, scalar / elapsed, dense / elapsed);
    }
    dispose(f);
}

int main(int argc, char **argv)
{
    if (argc == 1) {
        self_test();
    } else if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        for (size_t width = 1; width <= 2; ++width) {
            report(make_case(256, 4096, 1, width, 0));
            report(make_case(128, 1024, 64, width, 0));
        }
    } else {
        fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
