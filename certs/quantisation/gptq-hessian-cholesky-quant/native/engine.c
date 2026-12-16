#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define X86 1
#else
#define X86 0
#endif

enum { D = 8, LANES = 263, BATCHES = 16, C = 12, SHIFT = 13, S = 1 << SHIFT };
typedef int64_t Batch[LANES];
typedef struct {
    Batch h[D][D], g[D][D], u[D][D], s[D], w[D];
} Systems;

/* Each field is an array of signed 64-bit results, one per input system. */
enum {
    STEP = 0, KKT = STEP + D, EAGER = KKT + D, LAZY = EAGER + D,
    DELTA = LAZY + D, LAZY_DELTA = DELTA + D, MARGIN = LAZY_DELTA + D,
    QUAD, SUM, BOUNDARY, FIELDS
};
typedef struct { Batch value[FIELDS]; } Evidence;
static Systems input;
static Evidence expected, actual;

static void fail(const char *reason)
{
    fprintf(stderr, "FAIL native %s\n", reason);
    exit(EXIT_FAILURE);
}

/* The oracle works on one system at a time. It uses signed division and
   remainder to implement round-to-nearest with ties to even. */
static int64_t nearest(int64_t x)
{
    int64_t whole = x / S, rest = x % S;
    int64_t mag = rest < 0 ? -rest : rest;
    if (mag > S / 2 || (mag == S / 2 && whole % 2 != 0))
        whole += rest < 0 ? -1 : 1;
    return S * whole;
}

static uint32_t sample(void)
{
    static uint32_t state = UINT32_C(30197);
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    return state >> 12;
}

/* V = U^-1 by back substitution. Form H = V diag(s) V^T and
   G = C H^-1 = U^T diag(C/s) U, then check their product independently. */
static void generate(int lane)
{
    static const int scales[] = {1, 2, 3, 4, 6, 12};
    int64_t v[D][D] = {{0}};
    for (int i = 0; i < D; ++i) {
        input.s[i][lane] = scales[sample() % 6];
        int64_t w = (int)(sample() % (8 * S)) - 4 * S;
        if (lane == 0) w = (i - 4) * S;
        if (lane == 1 || lane == 2) w = (lane == 1 ? 1 : -1) * (2 * (i % 4) + 1) * (S / 2);
        input.w[i][lane] = w;
        for (int j = i; j < D; ++j) {
            int entry = lane == 0 ? 0 : lane < 3 ? -1 : (int)(sample() % 3) - 1;
            input.u[i][j][lane] = i == j ? 1 : entry;
        }
    }
    for (int i = D - 1; i >= 0; --i) {
        v[i][i] = 1;
        for (int j = i + 1; j < D; ++j)
            for (int k = i + 1; k <= j; ++k)
                v[i][j] -= input.u[i][k][lane] * v[k][j];
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            int64_t h = 0, g = 0;
            for (int k = 0; k < D; ++k) {
                h += v[i][k] * input.s[k][lane] * v[j][k];
                g += input.u[k][i][lane] * (C / input.s[k][lane]) * input.u[k][j][lane];
            }
            input.h[i][j][lane] = h;
            input.g[i][j][lane] = g;
        }
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            int64_t product = 0;
            for (int k = 0; k < D; ++k)
                product += input.h[i][k][lane] * input.g[k][j][lane];
            if (product != C * (i == j)) fail("scaled inverse");
        }
    }
}

static int64_t divide_exact(int64_t x, int64_t pivot)
{
    if (pivot <= 0 || x % pivot != 0) fail("nonintegral Schur division");
    return x / pivot;
}

/* Recompute the active inverse after each step. No U or s reads here. */
static void solve_row(int lane)
{
    int64_t g[D][D], w[D], error[D], cost = 0;
    for (int i = 0; i < D; ++i) {
        w[i] = input.w[i][lane];
        for (int j = 0; j < D; ++j) g[i][j] = input.g[i][j][lane];
    }
    for (int q = 0; q < D; ++q) {
        int64_t rounded = nearest(w[q]);
        int64_t delta = w[q] - rounded;
        expected.value[EAGER + q][lane] = expected.value[LAZY + q][lane] = rounded;
        expected.value[DELTA + q][lane] = expected.value[LAZY_DELTA + q][lane] = delta;
        error[q] = input.w[q][lane] - rounded;
        cost += divide_exact(C * delta * delta, g[q][q]);
        for (int i = q + 1; i < D; ++i) {
            w[i] -= divide_exact(delta * g[i][q], g[q][q]);
            for (int j = q + 1; j < D; ++j)
                g[i][j] -= divide_exact(g[i][q] * g[q][j], g[q][q]);
        }
    }
    int64_t quad = 0;
    for (int i = 0; i < D; ++i) {
        int64_t dot = 0;
        for (int j = 0; j < D; ++j) dot += input.h[i][j][lane] * error[j];
        quad += dot * error[i];
    }
    if (quad != cost) fail("Schur quadratic decomposition");
    expected.value[QUAD][lane] = quad;
    expected.value[SUM][lane] = cost;
    expected.value[BOUNDARY][lane] = 0;
}

static void single_step(int q)
{
    for (int lane = 0; lane < LANES; ++lane) {
        int64_t w = input.w[q][lane], residual = w - nearest(w);
        int coupled = 0;
        for (int i = 0; i < D; ++i) {
            expected.value[STEP + i][lane] = -residual * input.g[q][i][lane];
            expected.value[KKT + i][lane] = 0;
            if (i != q && input.h[q][i][lane] != 0) coupled = 1;
        }
        int64_t margin = input.h[q][q][lane] * input.g[q][q][lane] - C;
        if (margin < 0 || (margin > 0) != coupled) fail("diagonal inequality");
        expected.value[MARGIN][lane] = margin;
    }
}

/* Instantiate the same fixed-point operations on 1, 4 and 8 lanes. */
#define NAME scalar
#define WIDTH 1
#define ATTR
#define VEC int64_t
#define LOAD(p) (*(p))
#define STORE(p,x) (*(p) = (x))
#define SET(v) ((int64_t)(v))
#define ADD(a,b) ((a) + (b))
#define SUB(a,b) ((a) - (b))
#define MUL(a,b) ((a) * (b))
#define SHR(a,b) ((a) >> (b))
#define AND(a,b) ((a) & (b))
#define OR(a,b) ((a) | (b))
#define XOR(a,b) ((a) ^ (b))
#include "kernel.h"

#if X86
#define NAME avx2
#define WIDTH 4
#define ATTR __attribute__((target("avx2")))
#define VEC __m256i
#define LOAD(p) _mm256_loadu_si256((const __m256i_u *)(p))
#define STORE(p,x) _mm256_storeu_si256((__m256i_u *)(p), (x))
#define SET _mm256_set1_epi64x
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define MUL _mm256_mul_epi32
#define SHR _mm256_srli_epi64
#define AND _mm256_and_si256
#define OR _mm256_or_si256
#define XOR _mm256_xor_si256
#include "kernel.h"

#define NAME avx512f
#define WIDTH 8
#define ATTR __attribute__((target("avx512f")))
#define VEC __m512i
#define LOAD _mm512_loadu_si512
#define STORE _mm512_storeu_si512
#define SET _mm512_set1_epi64
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define MUL _mm512_mul_epi32
#define SHR _mm512_srli_epi64
#define AND _mm512_and_si512
#define OR _mm512_or_si512
#define XOR _mm512_xor_si512
#include "kernel.h"
#endif

typedef struct {
    const char *name;
    void (*kernel)(int, int, int, int);
    int width;
} Path;

static int dispatch(Path paths[3])
{
    int n = 0;
    paths[n++] = (Path){"scalar", scalar, 1};
#if X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        paths[n++] = (Path){"avx2", avx2, 4};
    if (__builtin_cpu_supports("avx512f"))
        paths[n++] = (Path){"avx512f", avx512f, 8};
#endif
    return n;
}

static void run(Path path, int q, int block)
{
    int end = LANES - LANES % path.width;
    path.kernel(0, end, q, block);
    if (end < LANES) scalar(end, LANES, q, block);
}

static int match(void)
{
    return memcmp(actual.value, expected.value, sizeof expected.value) == 0;
}

static void verify(Path path, int q, int block)
{
    /* Poison the destination to detect a missing write, including tail lanes. */
    memset(actual.value, 0xa5, sizeof actual.value);
    run(path, q, block);
    if (match()) return;
    for (int f = 0; f < FIELDS; ++f) {
        for (int i = 0; i < LANES; ++i) {
            if (actual.value[f][i] != expected.value[f][i]) {
                fprintf(stderr, "%s q=%d block=%d field=%d lane=%d got=%" PRId64
                        " expected=%" PRId64 "\n", path.name, q, block, f, i,
                        actual.value[f][i], expected.value[f][i]);
                fail("certificate mismatch");
            }
        }
    }
    fail("representation mismatch");
}

static int mutations(Path path)
{
    /* Freeze the oracle. Perturb inputs on a known coupled, nonzero step. */
    int64_t *faults[] = {&input.h[1][0][1], &input.g[1][0][1], &input.s[0][1],
                         &input.u[0][6][1], &input.w[0][1]};
    const int lanes[] = {0, 7, LANES - 1};
    int count = 0;
    for (size_t i = 0; i < sizeof faults / sizeof faults[0]; ++i) {
        ++*faults[i];
        run(path, 0, 4);
        --*faults[i];
        if (match()) fail("undetected input fault");
        ++count;
    }
    verify(path, 0, 4);
    for (int f = 0; f < FIELDS; ++f) {
        for (size_t i = 0; i < sizeof lanes / sizeof lanes[0]; ++i) {
            int64_t bit = INT64_C(1) << ((f + 23 * i) % 63);
            actual.value[f][lanes[i]] ^= bit;
            if (match()) fail("undetected bit flip");
            actual.value[f][lanes[i]] ^= bit;
            ++count;
        }
    }
    return count;
}

static uint32_t bits(float x)
{
    uint32_t result;
    memcpy(&result, &x, sizeof result);
    return result;
}

static float cholesky_pivot(float ridge, const uint32_t words[4])
{
    volatile float l00 = sqrtf(120998.0f + ridge);
    volatile float l10 = 121345.0f / l00;
    volatile float square = l10 * l10;
    volatile float pivot = (121693.0f + ridge) - square;
    if (bits(l00) != words[0] || bits(l10) != words[1] ||
        bits(square) != words[2] || bits(pivot) != words[3])
        fail("binary32 intermediate");
    return pivot;
}

static void binary32(void)
{
    const uint32_t plain[] = {0x43adec80, 0x43ae6c31, 0x47edae81, 0xbc000000};
    const uint32_t damped[] = {0x43adecaf, 0x43ae6c02, 0x47edae01, 0x3fff0000};
    if (FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 ||
        sizeof(float) != sizeof(uint32_t)) fail("binary32 required");
    float bad = cholesky_pivot(0.0f, plain), good = cholesky_pivot(1.0f, damped);
    if (!isnan(sqrtf(bad)) || bits(sqrtf(good)) != 0x3fb4aa5a)
        fail("binary32 Cholesky");
    printf("binary32 pivot=%.9g sqrt=NaN damped_pivot=%.9g\n", (double)bad, (double)good);
}

static double seconds(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) fail("clock");
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void benchmark(const Path *paths, int count)
{
    enum { REPEATS = 512, TRIALS = 7 };
    double samples[3][TRIALS];
    single_step(3);
    for (int trial = 0; trial < TRIALS; ++trial) {
        for (int j = 0; j < count; ++j) {
            int p = (trial + j) % count;
            verify(paths[p], 3, 4);
            double start = seconds();
            for (int i = 0; i < REPEATS; ++i) run(paths[p], 3, 4);
            double elapsed = seconds() - start;
            if (!match() || elapsed <= 0) fail("benchmark");
            int pos = trial;
            while (pos && elapsed < samples[p][pos - 1]) {
                samples[p][pos] = samples[p][pos - 1];
                --pos;
            }
            samples[p][pos] = elapsed;
        }
    }
    for (int p = 0; p < count; ++p) {
        double median = samples[p][TRIALS / 2];
        printf("bench %s ns/row=%.2f speedup=%.3fx\n", paths[p].name,
               median * 1e9 / (REPEATS * LANES), samples[0][TRIALS / 2] / median);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench"))) {
        fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return EXIT_FAILURE;
    }
    Path paths[3];
    int n = dispatch(paths), rejected[3] = {0}, rows = 0;
    binary32();
    for (int b = 0; b < BATCHES; ++b) {
        for (int lane = 0; lane < LANES; ++lane) {
            generate(lane);
            solve_row(lane);
        }
        for (int q = 0; q < D; ++q) {
            single_step(q);
            for (int block = 1; block <= D; block *= 2) {
                for (int p = 0; p < n; ++p) verify(paths[p], q, block);
                rows += LANES;
            }
            if (b == 0 && q == 0)
                for (int p = 0; p < n; ++p) rejected[p] = mutations(paths[p]);
        }
    }
    printf("native systems=%d d=%d columns=%d blocks=1,2,4,8\n",
           BATCHES * LANES, D, BATCHES * LANES * D);
    for (int p = 0; p < n; ++p)
        printf("PASS %s rows=%d words=%d differing_bits=0 mutations_rejected=%d\n",
               paths[p].name, rows, rows * FIELDS, rejected[p]);
    if (argc == 2) benchmark(paths, n);
    return EXIT_SUCCESS;
}
