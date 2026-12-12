#include "engine.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GROUPS = 256, COUNT = GROUPS * BATCH, PATHS = 3, TRIALS = 7, REPEATS = 64 };
static inputs data[GROUPS];
static outputs expected[GROUPS], actual[GROUPS];
static const struct {
    const char *name;
    kernel *axb, *step;
} paths[PATHS] = {
    {"Scalar", scalar_axb, scalar_step},
    {"AVX2", avx2_axb, avx2_step},
    {"AVX-512F", avx512f_axb, avx512f_step}
};

static void require(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static int32_t draw(int radius, int index)
{
    static uint32_t state = UINT32_C(0x79ba001d);
    if (index < 3)
        return (index - 1) * radius;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (int32_t)(state % (uint32_t)(2 * radius + 1)) - radius;
}

static void populate(inputs *in, int group)
{
    for (int l = 0; l < BATCH; ++l) {
        int index = group * BATCH + l;
        for (int i = 0; i < N; ++i) {
            in->h[i][l] = draw(2, index);
            for (int j = 0; j < N; ++j) {
                in->a.e[i][j][l] = draw(64, index);
                in->x.e[i][j][l] = draw(64, index);
                in->b.e[i][j][l] = draw(64, index);
                in->g.e[i][j][l] = draw(2, index);
            }
        }
    }
}

static int32_t narrow(int64_t n)
{
    require(n >= INT32_MIN && n <= INT32_MAX, "reference overflow");
    return (int32_t)n;
}

/* Expand all sums directly, avoiding the kernels' intermediates AX and T. */
static int reference(const inputs *in, outputs *out, int l)
{
    int64_t y[N][N], z[N][N];
    int noncommuting = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            y[i][j] = i == j ? DAMPING : 0;
            z[i][j] = (i == j ? Q : 0) + (int64_t)in->h[i][l] * in->h[j][l];
            for (int k = 0; k < N; ++k)
                y[i][j] += (int64_t)in->g.e[i][k][l] * in->g.e[j][k][l];
        }

    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            int64_t axb = 0, yy = 3 * Q * Q * y[i][j], zz = 3 * Q * Q * z[i][j];
            int64_t commutator = 0;
            for (int k = 0; k < N; ++k) {
                commutator += y[i][k] * z[k][j] - z[i][k] * y[k][j];
                for (int r = 0; r < N; ++r) {
                    /* (Bᵀ ⊗ A) at coordinates (j,i), (r,k). */
                    axb += (int64_t)in->b.e[r][j][l] * in->a.e[i][k][l] * in->x.e[k][r][l];
                    yy -= y[i][k] * z[k][r] * y[r][j];
                    zz -= z[i][k] * y[k][r] * z[r][j];
                }
            }
            noncommuting |= commutator != 0;
            out->axb.e[i][j][l] = narrow(axb);
            out->y.e[i][j][l] = narrow(yy);
            out->z.e[i][j][l] = narrow(zz);
        }
    return noncommuting;
}

static unsigned differences(const matrix *a, const matrix *b)
{
    unsigned count = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int l = 0; l < BATCH; ++l) {
                uint32_t x = (uint32_t)a->e[i][j][l] ^ (uint32_t)b->e[i][j][l];
                while (x) {
                    ++count;
                    x &= x - 1;
                }
            }
    return count;
}

static void run(kernel *f)
{
    for (int g = 0; g < GROUPS; ++g)
        f(&data[g], &actual[g]);
}

static unsigned different_bits(void)
{
    unsigned bits = 0;
    for (int g = 0; g < GROUPS; ++g) {
        bits += differences(&actual[g].axb, &expected[g].axb);
        bits += differences(&actual[g].y, &expected[g].y);
        bits += differences(&actual[g].z, &expected[g].z);
    }
    return bits;
}

static void verify(void)
{
    for (int p = 0; p < PATHS; ++p) {
        memset(actual, 0x5a, sizeof actual);
        run(paths[p].axb);
        run(paths[p].step);
        unsigned bits = different_bits();
        printf("%s vs expanded sums: %u differing bits of %d\n", paths[p].name,
               bits, 32 * 3 * N * N * COUNT);
        require(bits == 0, "kernel mismatch");
    }
}

#ifdef MUTATION_TESTS
enum fault injected = NONE;

static void mutations(void)
{
    int killed = 0, total = PATHS * (FAULT_COUNT - 1);
    for (int p = 0; p < PATHS; ++p)
        for (int m = 1; m < FAULT_COUNT; ++m) {
            injected = (enum fault)m;
            memcpy(actual, expected, sizeof actual);
            run(m <= TRANSPOSE_B ? paths[p].axb : paths[p].step);
            if (different_bits() != 0)
                ++killed;
            else
                fprintf(stderr, "survivor %s fault %d\n", paths[p].name, m);
        }
    injected = NONE;
    printf("Native mutations killed: %d/%d\n", killed, total);
    require(killed == total, "surviving native mutation");
}
#endif

static void print_matrix(const matrix *m, int l)
{
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            printf(" %" PRId32, m->e[i][j][l]);
}

static void dump_batch(const inputs *in, const outputs *out)
{
    for (int l = 0; l < BATCH; ++l) {
        print_matrix(&in->a, l);
        print_matrix(&in->x, l);
        print_matrix(&in->b, l);
        print_matrix(&out->axb, l);
        print_matrix(&in->g, l);
        for (int i = 0; i < N; ++i)
            printf(" %" PRId32, in->h[i][l]);
        print_matrix(&out->y, l);
        print_matrix(&out->z, l);
        putchar('\n');
    }
}

/* Only the timing report converts clock ticks to floating point. */
static void benchmark(int step)
{
    clock_t ticks[PATHS][TRIALS];
    for (int t = 0; t < TRIALS; ++t)
        for (int i = 0; i < PATHS; ++i) {
            int p = (i + t) % PATHS;
            kernel *f = step ? paths[p].step : paths[p].axb;
            run(f);
            clock_t start = clock();
            for (int r = 0; r < REPEATS; ++r)
                run(f);
            clock_t stop = clock();
            require(start != (clock_t)-1 && stop != (clock_t)-1 && start < stop,
                    "process CPU clock unavailable");
            require(different_bits() == 0, "timed kernel mismatch");
            clock_t dt = stop - start;
            int j = t;
            while (j > 0 && ticks[p][j - 1] > dt) {
                ticks[p][j] = ticks[p][j - 1];
                --j;
            }
            ticks[p][j] = dt;
        }
    printf("%s median of %d process CPU trials (%d matrices each)\n",
           step ? "Coupled step" : "AXB", TRIALS, COUNT * REPEATS);
    for (int p = 0; p < PATHS; ++p) {
        double median = (double)ticks[p][TRIALS / 2];
        printf("  %-8s %8.2f ns/matrix  %5.2fx\n", paths[p].name,
               median * 1e9 / CLOCKS_PER_SEC / COUNT / REPEATS,
               (double)ticks[0][TRIALS / 2] / median);
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--dump") == 0) {
        for (int g = 0; g < GROUPS; ++g) {
            populate(&data[g], g);
            scalar_axb(&data[g], &actual[g]);
            scalar_step(&data[g], &actual[g]);
            dump_batch(&data[g], &actual[g]);
        }
        require(fflush(stdout) == 0 && !ferror(stdout), "output failed");
        return EXIT_SUCCESS;
    }
    require(argc == 1 || (argc == 2 && strcmp(argv[1], "--bench") == 0),
            "usage: engine [--dump | --bench]");
    require(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f"),
            "verification requires AVX2 and AVX-512F");
    int noncommuting = 0;
    for (int g = 0; g < GROUPS; ++g) {
        populate(&data[g], g);
        for (int l = 0; l < BATCH; ++l)
            noncommuting += reference(&data[g], &expected[g], l);
    }
    printf("%d cases per kernel, %d non-commuting pairs\n", COUNT, noncommuting);
    require(noncommuting > COUNT / 2, "insufficient non-commuting cases");
    verify();
#ifdef MUTATION_TESTS
    mutations();
#endif
    if (argc == 2) {
        benchmark(0);
        benchmark(1);
    }
    return EXIT_SUCCESS;
}
