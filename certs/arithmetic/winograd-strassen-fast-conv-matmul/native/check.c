#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { COUNT = 8192, BATCH = 1024, PATHS = 3, TRIALS = 7 };

static void fail(const char *reason)
{
    fprintf(stderr, "%s\n", reason);
    exit(EXIT_FAILURE);
}

/* Independent references use int64_t dot products and no transform code. */
static void direct1(size_t n, const int32_t *d, const int32_t *g, int32_t *out)
{
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            int64_t s = 0;
            for (size_t k = 0; k < 3; ++k) {
                s += (int64_t)d[(j+k)*n+i] * g[k*n+i];
            }
            out[j*n+i] = (int32_t)s;
        }
    }
}

static void direct2(size_t n, const int32_t *d, const int32_t *g, int32_t *out)
{
    for (size_t i = 0; i < n; ++i) {
        for (size_t p = 0; p < 4; ++p) {
            int64_t s = 0;
            for (size_t k = 0; k < 9; ++k) {
                const size_t pos = 4*(p/2 + k/3) + p%2 + k%3;
                s += (int64_t)d[pos*n+i] * g[k*n+i];
            }
            out[p*n+i] = (int32_t)s;
        }
    }
}

static void direct4(size_t n, const int32_t *a, const int32_t *b, int32_t *out)
{
    for (size_t i = 0; i < n; ++i) {
        for (size_t p = 0; p < 16; ++p) {
            int64_t s = 0;
            for (size_t k = 0; k < 4; ++k) {
                s += (int64_t)a[(4*(p/4)+k)*n+i] * b[(4*k+p%4)*n+i];
            }
            out[p*n+i] = (int32_t)s;
        }
    }
}

struct operation {
    const char *name;
    size_t left, right, outputs, repeats;
    batch_kernel *direct;
    batch_kernel *fn[PATHS];
};

static const char *const paths[PATHS] = {"scalar", "avx2", "avx512f"};
static const struct operation ops[] = {
    {"win1", 4, 3, 2, 8192, direct1, {win1_scalar, win1_avx2, win1_avx512}},
    {"win2", 16, 9, 4, 2048, direct2, {win2_scalar, win2_avx2, win2_avx512}},
    {"strassen", 16, 16, 16, 1024, direct4,
     {strassen_scalar, strassen_avx2, strassen_avx512}}
};

static int32_t *buffer(size_t components)
{
    int32_t *p = malloc(COUNT * components * sizeof *p);
    if (p == NULL) {
        fail("allocation failed");
    }
    return p;
}

static int32_t *read_array(FILE *f, size_t components, int input)
{
    int32_t *p = buffer(components);
    const size_t words = COUNT * components;
    if (fread(p, sizeof *p, words, f) != words) {
        fail("truncated test batch");
    }
    for (size_t i = 0; input && i < words; ++i) {
        if (p[i] < -127 || p[i] > 127) {
            fail("input outside the proven integer range");
        }
    }
    return p;
}

static size_t differing_bits(const int32_t *a, const int32_t *b, size_t words)
{
    size_t differences = 0;
    for (size_t i = 0; i < words; ++i) {
        uint32_t mask = (uint32_t)a[i] ^ (uint32_t)b[i];
        while (mask != 0) {
            mask &= mask - 1u;
            ++differences;
        }
    }
    return differences;
}

/* Time repeated calls on the final (dense) part of each component. */
static void compact(int32_t *p, size_t components)
{
    for (size_t i = 0; i < components; ++i) {
        memmove(p + i*BATCH, p + (i+1)*COUNT - BATCH, BATCH * sizeof *p);
    }
}

static clock_t median(clock_t ticks[TRIALS])
{
    for (size_t i = 1; i < TRIALS; ++i) {
        const clock_t v = ticks[i];
        size_t j = i;
        while (j > 0 && ticks[j-1] > v) {
            ticks[j] = ticks[j-1];
            --j;
        }
        ticks[j] = v;
    }
    return ticks[TRIALS/2];
}

static void benchmark(const struct operation *op, int32_t *a, int32_t *b,
                      int32_t *out, int32_t *expected)
{
    clock_t times[PATHS][TRIALS];
    double ns[PATHS];
    compact(a, op->left);
    compact(b, op->right);
    compact(expected, op->outputs);
    for (size_t t = 0; t < TRIALS; ++t) {
        for (size_t j = 0; j < PATHS; ++j) {
            const size_t k = (t+j)%PATHS;
            batch_kernel *fn = op->fn[k];
            fn(BATCH, a, b, out);
            const clock_t start = clock();
            for (size_t r = 0; r < op->repeats; ++r) {
                fn(BATCH, a, b, out);
            }
            const clock_t end = clock();
            if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start) {
                fail("cannot measure process CPU time");
            }
            times[k][t] = end - start;
            if (memcmp(expected, out, op->outputs * BATCH * sizeof *out) != 0) {
                fail("timed result disagrees with the oracle");
            }
        }
    }
    printf("%s median of %d CPU trials, ns/case", op->name, TRIALS);
    for (size_t k = 0; k < PATHS; ++k) {
        ns[k] = 1e9 * (double)median(times[k]) /
                ((double)CLOCKS_PER_SEC * BATCH * (double)op->repeats);
        printf(" %s=%.3f (%.2fx)", paths[k], ns[k], ns[0]/ns[k]);
    }
    putchar('\n');
}

static int run(const struct operation *op, FILE *f, int timed)
{
    int32_t *a = read_array(f, op->left, 1);
    int32_t *b = read_array(f, op->right, 1);
    int32_t *oracle = read_array(f, op->outputs, 0);
    int32_t *direct = buffer(op->outputs);
    int32_t *out = buffer(op->outputs);
    const size_t length = op->outputs * COUNT;
    op->direct(COUNT, a, b, direct);
    if (differing_bits(oracle, direct, length) != 0) {
        fail("oracle disagrees with direct reference");
    }
    int mismatch = 0;
    for (size_t k = 0; k < PATHS; ++k) {
        memset(out, 0xa5, length * sizeof *out);
        op->fn[k](COUNT, a, b, out);
        const size_t ref = differing_bits(out, direct, length);
        const size_t exact = differing_bits(out, oracle, length);
        printf("%s %s cases=%d differing bits: direct=%zu oracle=%zu\n",
               op->name, paths[k], COUNT, ref, exact);
        if (ref != 0 || exact != 0) {
            fprintf(stderr, "MISMATCH %s %s\n", op->name, paths[k]);
            mismatch = 1;
        }
    }
    if (timed && !mismatch) {
        benchmark(op, a, b, out, oracle);
    }
    free(out);
    free(direct);
    free(oracle);
    free(b);
    free(a);
    return mismatch;
}

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "--bench") != 0)) {
        fail("expected a corpus file and optional --bench");
    }
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fail("the full native checks require AVX2 and AVX-512F");
    }
    FILE *f = fopen(argv[1], "rb");
    int32_t count;
    if (f == NULL || fread(&count, sizeof count, 1, f) != 1 || count != COUNT) {
        fail("invalid test corpus");
    }
    int mismatch = 0;
    for (size_t i = 0; i < sizeof ops / sizeof ops[0]; ++i) {
        mismatch |= run(&ops[i], f, argc == 3);
    }
    if (fgetc(f) != EOF || ferror(f) || fclose(f) != 0) {
        fail("unexpected data or error at end of corpus");
    }
    return mismatch ? 2 : 0;
}
