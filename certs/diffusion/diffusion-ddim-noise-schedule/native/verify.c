// SPDX-License-Identifier: Apache-2.0
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define X86_SIMD 1
#endif

/* Each ordered pair with s < t is a possible DDIM skip. The last point
   extends the strictly positive SNR schedule with a zero-SNR boundary. */
typedef struct { int64_t a, b, d; } Point;
static const Point grid[] = {
    {1, 0, 1},    {60, 11, 61}, {40, 9, 41},  {63, 16, 65},
    {24, 7, 25},  {35, 12, 37}, {12, 5, 13},  {15, 8, 17},
    {56, 33, 65}, {45, 28, 53}, {4, 3, 5},    {21, 20, 29},
    {20, 21, 29}, {3, 4, 5},    {28, 45, 53}, {33, 56, 65},
    {8, 15, 17},  {5, 12, 13},  {12, 35, 37}, {7, 24, 25},
    {16, 63, 65}, {9, 40, 41},  {11, 60, 61}, {0, 1, 1}
};

static const int64_t samples[][2] = {
    {100000, 100000}, {-100000, -100000}, {-100000, 100000}, {100000, -100000},
    {0, 0}, {0, 1}, {1, 0}, {1, -1}, {-1, 1}, {17, 123}, {-37, -19},
    {65537, -32769}, {-99991, 23}, {12345, -98765}, {-33, 87654}, {31415, 27182}
};

enum {
    POINTS = sizeof grid / sizeof grid[0], PAIRS = POINTS * (POINTS - 1) / 2,
    SAMPLES = sizeof samples / sizeof samples[0], ROWS = PAIRS * SAMPLES
};

typedef struct {
    int64_t a[ROWS], b[ROWS], d[ROWS], p[ROWS], q[ROWS], r[ROWS];
    int64_t x[ROWS], e[ROWS], xs[ROWS], xt[ROWS], beta[ROWS], claim[ROWS];
} Input;

enum Field {
    XS, VS, XT, VT, X_FROM_S, E_FROM_S, X_FROM_T, E_FROM_T,
    V_FORWARD, V_REVERSE, EPS_FORWARD, EPS_REVERSE, CLOSURE, LEAK, GAP, FIELDS
};
typedef struct { int64_t col[FIELDS][ROWS]; } Output;
typedef void (*Kernel)(const Input *, Output *, size_t, size_t);
typedef struct { const char *name; Kernel run; } Engine;

static int unit(int64_t a, int64_t b, int64_t d)
{
    return 0 <= a && a <= 65 && 0 <= b && b <= 65 && 1 <= d && d <= 65
        && a*a + b*b == d*d;
}

/* Check the domain before multiplying any untrusted values. */
static int valid(const Input *in, size_t i)
{
    const int64_t a = in->a[i], b = in->b[i], d = in->d[i];
    const int64_t p = in->p[i], q = in->q[i], r = in->r[i];
    const int64_t x = in->x[i], e = in->e[i];
    return unit(a, b, d) && unit(p, q, r) && a*r > p*d
        && -100000 <= x && x <= 100000 && -100000 <= e && e <= 100000
        && in->xs[i] == a*x + b*e && in->xt[i] == p*x + q*e
        && in->beta[i] == r*r*a*a - p*p*d*d && in->claim[i] == p*p*x*x;
}

/* Direct oracle. No inverse products or step recurrences are used here. */
static int generate(Input *in, Output *ref)
{
    if (grid[0].b != 0)
        return 0;
    size_t i = 0;
    for (int k = 0; k < SAMPLES; ++k) {
        const int64_t x = samples[k][0], e = samples[k][1];
        if (x < -100000 || x > 100000 || e < -100000 || e > 100000)
            return 0;
        for (int s = 0; s < POINTS; ++s) {
            const int64_t a = grid[s].a, b = grid[s].b, d = grid[s].d;
            if (!unit(a, b, d))
                return 0;
            for (int t = s+1; t < POINTS; ++t, ++i) {
                const int64_t p = grid[t].a, q = grid[t].b, r = grid[t].d;
                if (!unit(p, q, r) || (p == 0) != (t == POINTS-1))
                    return 0;
                in->a[i] = a;
                in->b[i] = b;
                in->d[i] = d;
                in->p[i] = p;
                in->q[i] = q;
                in->r[i] = r;
                in->x[i] = x;
                in->e[i] = e;
                in->xs[i] = a*x + b*e;
                in->xt[i] = p*x + q*e;
                in->beta[i] = (a*q)*(a*q) - (p*b)*(p*b);
                in->claim[i] = (p*x)*(p*x);
                if (!valid(in, i))
                    return 0;

                ref->col[XS][i] = in->xs[i];
                ref->col[VS][i] = a*e - b*x;
                ref->col[XT][i] = in->xt[i];
                ref->col[VT][i] = p*e - q*x;
                ref->col[X_FROM_S][i] = d*d*x;
                ref->col[E_FROM_S][i] = d*d*e;
                ref->col[X_FROM_T][i] = r*r*x;
                ref->col[E_FROM_T][i] = r*r*e;
                ref->col[V_FORWARD][i] = d*d*in->xt[i];
                ref->col[V_REVERSE][i] = r*r*in->xs[i];
                ref->col[EPS_FORWARD][i] = a*in->xt[i];
                ref->col[EPS_REVERSE][i] = p ? p*in->xs[i] : INT64_MIN;
                ref->col[CLOSURE][i] = 0;
                ref->col[LEAK][i] = in->claim[i];
                ref->col[GAP][i] = 0;
            }
        }
    }
    return i == ROWS;
}

/* Signed 32 x 32 -> 64 products suffice even for the vector paths.
   |XS|, |VS|, |XT|, |VT| <= 2*65*100000. Inverse numerators are at most
   4*65^2*100000 = 1690000000. No result larger than that is multiplied
   again. All final sums and squares fit int64_t. */
static void scalar(const Input *in, Output *out, size_t first, size_t end)
{
    for (size_t i = first; i < end; ++i) {
        const int64_t a = in->a[i], b = in->b[i], p = in->p[i], q = in->q[i];
        const int64_t x = in->x[i], e = in->e[i], s = in->xs[i], t = in->xt[i];
        const int64_t vs = a*e - b*x, vt = p*e - q*x;
        const int64_t sx = a*s - b*vs, se = b*s + a*vs;
        const int64_t tx = p*t - q*vt, te = q*t + p*vt;
        const int64_t shift = t - q*e;
        out->col[XS][i] = a*x + b*e;
        out->col[VS][i] = vs;
        out->col[XT][i] = p*x + q*e;
        out->col[VT][i] = vt;
        out->col[X_FROM_S][i] = sx;
        out->col[E_FROM_S][i] = se;
        out->col[X_FROM_T][i] = tx;
        out->col[E_FROM_T][i] = te;
        out->col[V_FORWARD][i] = p*sx + q*se;
        out->col[V_REVERSE][i] = a*tx + b*te;
        out->col[EPS_FORWARD][i] = p*(s-b*e) + a*q*e;
        out->col[EPS_REVERSE][i] = p ? a*shift + p*b*e : INT64_MIN;
        out->col[CLOSURE][i] = p*p*b*b + in->beta[i] - a*a*q*q;
        out->col[LEAK][i] = shift*shift;
        out->col[GAP][i] = shift*shift - in->claim[i];
    }
}

#ifdef X86_SIMD
#define KERNEL __attribute__((target("avx2"))) static void avx2
#define V __m256i
#define WIDTH 4
#define LOAD(ptr) _mm256_loadu_si256((const __m256i *)(ptr))
#define STORE(ptr, value) _mm256_storeu_si256((__m256i *)(ptr), (value))
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define MUL _mm256_mul_epi32
#define MARK_ZERO(p, v) _mm256_blendv_epi8((v), _mm256_set1_epi64x(INT64_MIN), \
    _mm256_cmpeq_epi64((p), _mm256_setzero_si256()))
#include "simd.inc"

#define KERNEL __attribute__((target("avx512f"))) static void avx512f
#define V __m512i
#define WIDTH 8
#define LOAD(ptr) _mm512_loadu_si512(ptr)
#define STORE(ptr, value) _mm512_storeu_si512((ptr), (value))
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define MUL _mm512_mul_epi32
#define MARK_ZERO(p, v) _mm512_mask_mov_epi64((v), \
    _mm512_cmpeq_epi64_mask((p), _mm512_setzero_si512()), _mm512_set1_epi64(INT64_MIN))
#include "simd.inc"
#endif

/* The last supported engine is the default. The builtins also account for
   operating-system support for saving the corresponding vector state. */
static int dispatch(Engine *engines)
{
    int count = 0;
    engines[count++] = (Engine){"scalar", scalar};
#ifdef X86_SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = (Engine){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = (Engine){"avx512f", avx512f};
#endif
    return count;
}

static int equal(const Output *a, const Output *b)
{
    return memcmp(a->col, b->col, sizeof a->col) == 0;
}

/* Test the smallest batches, misaligned starts and every remainder. Check
   both guard regions on each column, including for empty spans. */
static int check_spans(Kernel run, const Input *in, const Output *ref, Output *out)
{
    _Alignas(64) static Output want;
    for (size_t offset = 0; offset < 2; ++offset) {
        for (size_t n = 0; n < 16; ++n) {
            memset(&want, 0xa5, sizeof want);
            memset(out, 0xa5, sizeof *out);
            for (int f = 0; f < FIELDS; ++f) {
                memcpy(want.col[f] + offset, ref->col[f] + offset, n*sizeof(int64_t));
            }
            run(in, out, offset, offset+n);
            if (!equal(out, &want))
                return 0;
        }
    }
    return 1;
}

/* These single-unit faults remain bounded. Check the input guard AND
   require the engine to show the predicted discrepancy when bypassing it. */
static int inject(Kernel run, Input *in, Output *out, const Output *ref, size_t i,
                  int64_t *slot, enum Field field, int64_t delta)
{
    ++*slot;
    const int rejected = !valid(in, i);
    run(in, out, 0, ROWS);
    --*slot;
    return rejected && delta != 0 && !equal(out, ref)
        && out->col[field][i] == ref->col[field][i] + delta;
}

static int mutations(Kernel run, Input *in, const Output *ref, Output *out)
{
    int killed = 0;
    /* The first row has positive terminal signal. The last has none. */
    for (size_t i = 0; i < ROWS; i += ROWS-1) {
        killed += inject(run, in, out, ref, i, &in->a[i], XS, in->x[i]);
        killed += inject(run, in, out, ref, i, &in->b[i], VS, -in->x[i]);
        killed += inject(run, in, out, ref, i, &in->p[i], XT, in->x[i]);
        killed += inject(run, in, out, ref, i, &in->q[i], VT, -in->x[i]);
        killed += inject(run, in, out, ref, i, &in->x[i], XS, in->a[i]);
        killed += inject(run, in, out, ref, i, &in->e[i], VS, in->a[i]);
        killed += inject(run, in, out, ref, i, &in->xs[i], X_FROM_S, in->a[i]);
        killed += inject(run, in, out, ref, i, &in->xt[i], E_FROM_T, in->q[i]);
        killed += inject(run, in, out, ref, i, &in->beta[i], CLOSURE, 1);
        killed += inject(run, in, out, ref, i, &in->claim[i], GAP, -1);
        /* Denominators are checked before the numerator-only kernels. */
        ++in->d[i];
        killed += !valid(in, i);
        --in->d[i];
        ++in->r[i];
        killed += !valid(in, i);
        --in->r[i];
        run(in, out, 0, ROWS);
        if (!equal(out, ref))
            return -1;
        for (int f = 0; f < FIELDS; ++f) {
            const int64_t masks[] = {1, INT64_C(1) << 49};
            for (int b = 0; b < 2; ++b) {
                out->col[f][i] ^= masks[b];
                killed += !equal(out, ref);
                out->col[f][i] ^= masks[b];
            }
        }
    }
    return killed;
}

static int check_engine(Engine engine, Input *in, const Output *ref, Output *out)
{
    const int total = 2*(12 + 2*FIELDS);
    memset(out, 0xa5, sizeof *out);
    engine.run(in, out, 0, ROWS);
    if (!equal(out, ref) || !check_spans(engine.run, in, ref, out)) {
        fprintf(stderr, "%s: exact comparison or guard failed\n", engine.name);
        return 0;
    }
    const int killed = mutations(engine.run, in, ref, out);
    if (killed != total) {
        fprintf(stderr, "%s: rejected %d/%d mutations\n", engine.name, killed, total);
        return 0;
    }
    printf("native %s PASS differing_bits=0 guarded_spans=32 mutations=%d/%d\n",
           engine.name, killed, total);
    return 1;
}

static double now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec*1e9 + (double)ts.tv_nsec;
}

static int ascending(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

enum { MAX_ENGINES = 3, ROUNDS = 11, REPEATS = 256 };
static volatile int64_t sink;

static int bench(const Engine *engines, int count, const Input *in,
                 const Output *ref, Output *out)
{
    double elapsed[MAX_ENGINES][ROUNDS];
    for (int round = 0; round < ROUNDS; ++round) {
        for (int offset = 0; offset < count; ++offset) {
            const int j = (round + offset) % count;
            const Kernel run = engines[j].run;
            run(in, out, 0, ROWS);
            const double start = now_ns();
            for (int k = 0; k < REPEATS; ++k) {
                run(in, out, 0, ROWS);
                sink = out->col[k % FIELDS][k % ROWS];
            }
            const double dt = now_ns() - start;
            if (dt <= 0 || !equal(out, ref))
                return 0;
            elapsed[j][round] = dt / (ROWS*REPEATS);
        }
    }
    printf("bench rounds=%d batches_per_round=%d rows_per_batch=%d\n",
           ROUNDS, REPEATS, ROWS);
    for (int j = 0; j < count; ++j) {
        qsort(elapsed[j], ROUNDS, sizeof(double), ascending);
        const double median = elapsed[j][ROUNDS/2];
        printf("bench %s median_ns_per_row=%.3f speedup=%.3fx\n",
               engines[j].name, median, elapsed[0][ROUNDS/2]/median);
    }
    return 1;
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0)) {
        fputs("usage: verify [--bench]\n", stderr);
        return EXIT_FAILURE;
    }

    /* Align complete batches. Partial spans also exercise unaligned access. */
    _Alignas(64) static Input input;
    _Alignas(64) static Output oracle, reference, result;
    Engine engines[MAX_ENGINES];
    const int count = dispatch(engines);
    if (!generate(&input, &oracle)) {
        fputs("invalid witness generation\n", stderr);
        return EXIT_FAILURE;
    }
    scalar(&input, &reference, 0, ROWS);
    if (!equal(&oracle, &reference)) {
        fputs("scalar failed direct oracle\n", stderr);
        return EXIT_FAILURE;
    }
    for (int j = 0; j < count; ++j) {
        if (!check_engine(engines[j], &input, &reference, &result))
            return EXIT_FAILURE;
    }
    const Engine chosen = engines[count-1];
    chosen.run(&input, &result, 0, ROWS);
    if (!equal(&oracle, &result))
        return EXIT_FAILURE;
    const int singular = (POINTS-1)*SAMPLES;
    printf("native PASS dispatch=%s points=%d pairs=%d rows=%d fields=%d "
           "eps_reverse=%d singular=%d\n",
           chosen.name, POINTS, PAIRS, ROWS, FIELDS, ROWS-singular, singular);
    if (argc == 2 && !bench(engines, count, &input, &oracle, &result)) {
        fputs("benchmark verification failed\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
