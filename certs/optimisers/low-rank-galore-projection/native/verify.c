/* Independent bounded-integer checks for scaled orthogonal projection. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define X86 1
#else
#define X86 0
#endif

enum { M = 4, N = 7, R = 2, T = 3, CAP = 128, CASES = 4099 };
/* One extra cache line per field prevents power-of-two stride conflicts.
 * The extra cells also act as canaries on full batches. */
typedef int64_t Batch[CAP + 8];
typedef struct {
    Batch h, p[M][R], g[T][M][N];
    Batch m, n, r;
} Inputs;

/* Matrices occupy consecutive rows of the output buffer in row-major order. */
enum {
    COMPRESSED, LIFTED = COMPRESSED + R*N, ENERGY_G = LIFTED + M*N,
    ENERGY_R, ENERGY_ERROR, LHS, RHS,
    FULL_SLOTS, PROJECTED_SLOTS, SAVINGS, EMA, FULL_EMA = EMA + R*N,
    LIFTED_EMA = FULL_EMA + M*N, DEFECT = LIFTED_EMA + M*N,
    FIELDS = DEFECT + M*N
};
typedef struct { Batch v[FIELDS]; } Results;

#define TARGET
#define PROJECT scalar_project
#define OPTIMIZE scalar_optimize
#define WIDTH 1
#define V int64_t
#define CONST(x) ((int64_t)(x))
#define READ(p) (*(p))
#define WRITE(p, x) (*(p) = (x))
#define ADD(a, b) ((a) + (b))
#define SUB(a, b) ((a) - (b))
#define MUL(a, b) ((a) * (b))
#define MINIMUM(a, b) ((a) < (b) ? (a) : (b))
#include "kernels.h"

#if X86
#define TARGET __attribute__((target("avx2")))
#define PROJECT avx2_project
#define OPTIMIZE avx2_optimize
#define WIDTH 4
#define V __m256i
#define CONST _mm256_set1_epi64x
#define READ(p) _mm256_loadu_si256((const __m256i *)(p))
#define WRITE(p, x) _mm256_storeu_si256((__m256i *)(p), (x))
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define MUL _mm256_mul_epi32
#define MINIMUM(a, b) _mm256_blendv_epi8((a), (b), _mm256_cmpgt_epi64((a), (b)))
#include "kernels.h"

#define TARGET __attribute__((target("avx512f")))
#define PROJECT avx512_project
#define OPTIMIZE avx512_optimize
#define WIDTH 8
#define V __m512i
#define CONST _mm512_set1_epi64
#define READ _mm512_loadu_si512
#define WRITE _mm512_storeu_si512
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define MUL _mm512_mul_epi32
#define MINIMUM _mm512_min_epi64
#include "kernels.h"
#endif

typedef void (*Kernel)(const Inputs *, Results *, size_t, size_t);
typedef struct {
    const char *name;
    size_t width;
    Kernel project, optimize;
} Engine;

static size_t dispatch(Engine engines[3])
{
    engines[0] = (Engine){"scalar", 1, scalar_project, scalar_optimize};
    size_t count = 1;
#if X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = (Engine){"avx2", 4, avx2_project, avx2_optimize};
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = (Engine){"avx512f", 8, avx512_project, avx512_optimize};
#endif
    return count;
}

static void run(const Engine *engine, const Inputs *in, Results *out, size_t count)
{
    size_t split = count - count % engine->width;
    engine->project(in, out, 0, split);
    engine->optimize(in, out, 0, split);
    if (split < count) {
        scalar_project(in, out, split, count);
        scalar_optimize(in, out, split, count);
    }
}

static void require(bool ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static uint32_t next_word(uint32_t *state)
{
    *state = UINT32_C(1664525) * *state + UINT32_C(1013904223);
    return *state >> 8;
}

/* Two orthogonal columns from a quaternion, with signed row permutation.
 * The state-count dimensions are unrelated to the fixed kernel shape. */
static void generate(Inputs *in, size_t b, size_t id)
{
    static const int tuples[][5] = {
        {2,1,1,1,1}, {5,4,2,2,1}, {7,4,4,4,1}, {13,12,4,3,0}, {17,16,4,4,1}
    };
    const int *q = tuples[id % 5];
    int basis[M][R] = {{q[1], -q[2]}, {q[2], q[1]}, {q[3], q[4]}, {q[4], -q[3]}};
    uint32_t state = (uint32_t)id + 1;
    in->h[b] = q[0];
    for (int i = 0; i < M; ++i) {
        int sign = (next_word(&state) & 1) ? -1 : 1;
        for (int a = 0; a < R; ++a)
            in->p[i][a][b] = sign * basis[((size_t)i + id / 5) % M][a];
    }
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                int64_t x = (int)(next_word(&state) % 41) - 20;
                if (id % 11 == 0)
                    x = in->p[i][(t + j) % R][b];
                else if (id % 11 == 1)
                    x = 0;
                in->g[t][i][j][b] = x;
            }

    static const int edges[][3] = {
        {5,10,3}, {5,10,4}, {5,10,5}, {10,5,3}, {10,5,4}, {10,5,5},
        {3,3,2}, {1,1,1}, {32768,32768,32768}, {1,32768,1}, {32768,1,1}
    };
    if (id < sizeof edges / sizeof *edges) {
        in->m[b] = edges[id][0];
        in->n[b] = edges[id][1];
        in->r[b] = edges[id][2];
    } else {
        uint32_t m = next_word(&state) % 32768 + 1;
        uint32_t n = next_word(&state) % 32768 + 1;
        in->m[b] = m;
        in->n[b] = n;
        in->r[b] = next_word(&state) % (m < n ? m : n) + 1;
    }
}

/* Bounds before any kernel runs: |compressed| <= 4*17*20 = 1360,
 * |lifted| <= 46240, |residual| <= 52020, |EMA| <= 19*1360,
 * sum of compressed squares <= 14*1360^2, |p (compressed^2)| <=
 * 34*1360^2. All kernel multiply inputs fit signed 32 bits. The
 * largest bound on the energy check is 14*1360^2*289 + 28*52020^2
 * < 10^11. Slot counts reach 3*32768^2. Both fit int64_t.
 * The expanded reference defect is bounded by
 * 16*20^2*(2*17^4+(4*17^2)^2) < 10^10. */
static bool valid_input(const Inputs *in, size_t b)
{
    int64_t m = in->m[b], n = in->n[b], r = in->r[b], h = in->h[b];
    if (m < 1 || n < 1 || m > 32768 || n > 32768 || r < 1 || r > m || r > n ||
        h < 1 || h > 17)
        return false;
    for (int i = 0; i < M; ++i) {
        for (int a = 0; a < R; ++a)
            if (in->p[i][a][b] < -17 || in->p[i][a][b] > 17)
                return false;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < N; ++j)
                if (in->g[t][i][j][b] < -20 || in->g[t][i][j][b] > 20)
                    return false;
    }
    for (int a = 0; a < R; ++a)
        for (int c = 0; c < R; ++c) {
            int64_t dot = 0;
            for (int i = 0; i < M; ++i)
                dot += in->p[i][a][b] * in->p[i][c][b];
            if (dot != (a == c ? h*h : 0))
                return false;
        }
    return true;
}

/* This oracle uses PP^T directly, a closed-form EMA and an expanded
 * quadratic form for each coordinate of the second-moment discrepancy. */
static void reference(const Inputs *in, Results *out, size_t b, size_t id)
{
    require(valid_input(in, b), "invalid input or basis Gram matrix");
    int64_t h = in->h[b], d = h*h, pp[M][M] = {0}, form[M][M][M] = {0};
    for (int i = 0; i < M; ++i)
        for (int u = 0; u < M; ++u)
            for (int a = 0; a < R; ++a)
                pp[i][u] += in->p[i][a][b] * in->p[u][a][b];
    for (int i = 0; i < M; ++i)
        for (int u = 0; u < M; ++u)
            for (int v = 0; v < M; ++v) {
                form[i][u][v] = -pp[i][u] * pp[i][v];
                for (int a = 0; a < R; ++a)
                    form[i][u][v] += h * in->p[i][a][b] * in->p[u][a][b] * in->p[v][a][b];
            }

    int64_t total = 0, kept = 0, discarded = 0, cross = 0, lift_energy = 0;
    bool has_defect = false;
    for (int j = 0; j < N; ++j) {
        int64_t g[M], full[M];
        for (int i = 0; i < M; ++i) {
            g[i] = in->g[2][i][j][b];
            total += g[i]*g[i];
            full[i] = 4*in->g[0][i][j][b] + 6*in->g[1][i][j][b] + 9*g[i];
            out->v[FULL_EMA + i*N + j][b] = full[i];
        }
        for (int i = 0; i < M; ++i) {
            int64_t lift = 0, moment = 0, defect = 0;
            for (int u = 0; u < M; ++u) {
                lift += pp[i][u] * g[u];
                moment += pp[i][u] * full[u];
                for (int v = 0; v < M; ++v)
                    defect += form[i][u][v] * g[u] * g[v];
            }
            out->v[LIFTED + i*N + j][b] = lift;
            out->v[LIFTED_EMA + i*N + j][b] = moment;
            out->v[DEFECT + i*N + j][b] = defect;
            has_defect |= defect != 0;
            int64_t e = d*g[i] - lift;
            cross += e*lift;
            lift_energy += lift*lift;
            discarded += e*e;
        }
        for (int a = 0; a < R; ++a) {
            int64_t z = 0, ema = 0;
            for (int i = 0; i < M; ++i) {
                z += g[i] * in->p[i][a][b];
                ema += full[i] * in->p[i][a][b];
            }
            out->v[COMPRESSED + a*N + j][b] = z;
            out->v[EMA + a*N + j][b] = ema;
            kept += z*z;
        }
    }
    require(cross == 0 && lift_energy == d*kept && total*d*d == lift_energy + discarded,
            "Pythagorean identity");
    if (id % 11 == 0)
        require(total > 0 && discarded == 0 && has_defect, "in-span defect");
    if (id % 11 == 1)
        require(total == 0 && !has_defect, "zero control");
    out->v[ENERGY_G][b] = total;
    out->v[ENERGY_R][b] = kept;
    out->v[ENERGY_ERROR][b] = discarded;
    out->v[LHS][b] = out->v[RHS][b] = total*d*d;

    int64_t m = in->m[b], n = in->n[b], r = in->r[b];
    int64_t cost = m <= n ? m*r + 2*r*n : 2*m*r + n*r;
    int64_t numerator = m <= n ? m + 2*n : 2*m + n;
    require(cost == numerator*r, "memory ratio numerator");
    require((cost < 2*m*n) == (r <= (2*m*n - 1) / numerator), "strict savings threshold");
    out->v[FULL_SLOTS][b] = 2*m*n;
    out->v[PROJECTED_SLOTS][b] = cost;
    out->v[SAVINGS][b] = 2*m*n - cost;
}

/* Compare every bit, including the untouched lanes after a partial batch. */
static bool equal(const Results *a, const Results *b)
{
    return memcmp(a->v, b->v, sizeof a->v) == 0;
}

static void verify_bits(const Results *actual, const Results *expected, const Engine *e)
{
    if (equal(actual, expected))
        return;
    for (int f = 0; f < FIELDS; ++f)
        for (int b = 0; b < CAP + 8; ++b)
            if (actual->v[f][b] != expected->v[f][b]) {
                fprintf(stderr, "%s field=%d lane=%d expected=%" PRId64 " got=%" PRId64 "\n",
                        e->name, f, b, expected->v[f][b], actual->v[f][b]);
                exit(EXIT_FAILURE);
            }
    require(false, "inconsistent result representation");
}

static int corrupt_inputs(Inputs *in)
{
    int64_t *places[] = {&in->h[0], &in->p[0][0][0], &in->p[3][1][0],
                         &in->g[0][0][0][0], &in->g[T-1][M-1][N-1][0],
                         &in->m[0], &in->n[0], &in->r[0], &in->r[0]};
    /* Flipping this nonzero basis entry retains both column norms
     * while breaking their orthogonality. */
    int64_t bad[] = {18, -in->p[0][0][0], INT64_MIN, -21, INT64_MAX, 0, 32769, 0, 6};
    int count = (int)(sizeof bad / sizeof *bad);
    for (int i = 0; i < count; ++i) {
        int64_t saved = *places[i];
        *places[i] = bad[i];
        require(!valid_input(in, 0), "accepted bad input");
        *places[i] = saved;
    }
    return count;
}

static int corrupt_outputs(Results *actual, const Results *expected)
{
    for (int f = 0; f < FIELDS; ++f) {
        int64_t *slot = &actual->v[f][f % CAP];
        int64_t bit = INT64_C(1) << (f % 63);
        *slot ^= bit;
        require(!equal(actual, expected), "undetected output corruption");
        *slot ^= bit;
    }
    return FIELDS;
}

/* Change valid inputs after the oracle has taken its snapshot. A basis
 * sign flip preserves the projector and all energies, yet changes the
 * coordinates and the lifted square. The oldest gradient only affects EMA. */
static int corrupt_batch(const Engine *e, Inputs *in, Results *out, const Results *oracle)
{
    for (int fault = 0; fault < 3; ++fault) {
        if (fault == 0)
            for (int i = 0; i < M; ++i)
                in->p[i][0][0] *= -1;
        if (fault == 1)
            in->g[0][0][0][0] *= -1;
        if (fault == 2)
            in->r[0] += 1;
        require(valid_input(in, 0), "unexpected invalid fault");
        run(e, in, out, CAP);
        require(!equal(out, oracle), "undetected input substitution");
        if (fault == 0)
            require(out->v[LIFTED][0] == oracle->v[LIFTED][0] &&
                    out->v[DEFECT][0] != oracle->v[DEFECT][0], "sign sensitivity");
        if (fault == 1)
            require(out->v[EMA][0] != oracle->v[EMA][0], "forgotten history");
        if (fault == 2)
            require(out->v[SAVINGS][0] == 0, "misclassified crossover");
        generate(in, 0, 0);
    }
    run(e, in, out, CAP);
    verify_bits(out, oracle, e);
    return 3;
}

static void matrix(const Results *out, size_t b, int base, int rows)
{
    putchar('[');
    for (int i = 0; i < rows; ++i) {
        printf("%s[", i ? "," : "");
        for (int j = 0; j < N; ++j)
            printf("%s%" PRId64, j ? "," : "", out->v[base + i*N + j][b]);
        putchar(']');
    }
    putchar(']');
}

static void dump(const Inputs *in, const Results *out, size_t b)
{
    printf("{\"h\":%" PRId64 ",\"p\":[", in->h[b]);
    for (int i = 0; i < M; ++i)
        printf("%s[%" PRId64 ",%" PRId64 "]", i ? "," : "", in->p[i][0][b], in->p[i][1][b]);
    printf("],\"g\":[");
    for (int t = 0; t < T; ++t) {
        printf("%s[", t ? "," : "");
        for (int i = 0; i < M; ++i) {
            printf("%s[", i ? "," : "");
            for (int j = 0; j < N; ++j)
                printf("%s%" PRId64, j ? "," : "", in->g[t][i][j][b]);
            putchar(']');
        }
        putchar(']');
    }
    printf("],\"m\":%" PRId64 ",\"n\":%" PRId64 ",\"r\":%" PRId64,
           in->m[b], in->n[b], in->r[b]);
    printf(",\"full_slots\":%" PRId64 ",\"projected_slots\":%" PRId64,
           out->v[FULL_SLOTS][b], out->v[PROJECTED_SLOTS][b]);
    printf(",\"compressed\":");
    matrix(out, b, COMPRESSED, R);
    printf(",\"lifted\":");
    matrix(out, b, LIFTED, M);
    printf(",\"ema\":");
    matrix(out, b, EMA, R);
    printf(",\"full_ema\":");
    matrix(out, b, FULL_EMA, M);
    printf(",\"defect\":");
    matrix(out, b, DEFECT, M);
    puts("}");
}

static _Alignas(64) Inputs inputs;
static _Alignas(64) Results expected, actual;

static void prepare(size_t offset, size_t count)
{
    memset(&expected, 0x55, sizeof expected);
    for (size_t b = 0; b < count; ++b) {
        generate(&inputs, b, offset+b);
        reference(&inputs, &expected, b, offset+b);
    }
}

static void verify(const Engine *engines, size_t n, bool dumping)
{
    int mutations = 0;
    for (size_t offset = 0; offset < CASES; offset += CAP) {
        size_t length = CASES - offset > CAP ? CAP : CASES - offset;
        prepare(offset, length);
        if (offset == 0)
            mutations += corrupt_inputs(&inputs);
        for (size_t k = 0; k < n; ++k) {
            memset(&actual, 0x55, sizeof actual);
            run(&engines[k], &inputs, &actual, length);
            verify_bits(&actual, &expected, &engines[k]);
            if (offset == 0) {
                mutations += corrupt_outputs(&actual, &expected);
                mutations += corrupt_batch(&engines[k], &inputs, &actual, &expected);
            }
        }
        if (offset == 0 && dumping)
            for (size_t b = 0; b < 16; ++b)
                dump(&inputs, &actual, b);
    }
    for (size_t tail = 1; tail <= 7; ++tail) {
        prepare(0, 8 + tail);
        for (size_t k = 0; k < n; ++k) {
            memset(&actual, 0x55, sizeof actual);
            run(&engines[k], &inputs, &actual, 8 + tail);
            verify_bits(&actual, &expected, &engines[k]);
        }
    }
    if (!dumping) {
        printf("native cases=%d fields=%d tails=7 mutations=%d engines=", CASES, FIELDS, mutations);
        for (size_t k = 0; k < n; ++k)
            printf("%s%s", k ? "," : "", engines[k].name);
        printf(" selected=%s differing_bits=0 PASS\n", engines[n-1].name);
    }
}

enum { REPEAT = 1024, ROUNDS = 7 };

static double sample(const Engine *e, bool state)
{
    /* A volatile function pointer forces every timed invocation. Untimed
     * verification before and after excludes data generation and the oracle. */
    Kernel volatile fn = state ? e->optimize : e->project;
    run(e, &inputs, &actual, CAP);
    verify_bits(&actual, &expected, e);
    clock_t start = clock();
    for (int i = 0; i < REPEAT; ++i)
        fn(&inputs, &actual, 0, CAP);
    clock_t end = clock();
    require(start != (clock_t)-1 && end > start, "CPU clock unavailable");
    verify_bits(&actual, &expected, e);
    return 1e9 * (double)(end - start) / CLOCKS_PER_SEC / REPEAT / CAP;
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench(const Engine *engines, size_t n)
{
    prepare(0, CAP);
    printf("benchmark CPU time, median of %d rounds, %d cases/round\n", ROUNDS, REPEAT*CAP);
    for (int state = 0; state <= 1; ++state) {
        double times[3][ROUNDS];
        for (int round = 0; round < ROUNDS; ++round)
            for (size_t i = 0; i < n; ++i) {
                size_t k = ((size_t)round + i) % n;
                times[k][round] = sample(&engines[k], state != 0);
            }
        for (size_t k = 0; k < n; ++k) {
            qsort(times[k], ROUNDS, sizeof(double), compare_double);
            double median = times[k][ROUNDS/2];
            printf("%-10s %-8s %7.2f ns/case %.2fx\n", state ? "states" : "projection",
                   engines[k].name, median, times[0][ROUNDS/2] / median);
        }
    }
}

int main(int argc, char **argv)
{
    bool timing = argc == 2 && strcmp(argv[1], "--bench") == 0;
    bool dumping = argc == 2 && strcmp(argv[1], "--dump") == 0;
    require(argc == 1 || timing || dumping, "expected --bench, --dump or no argument");
    Engine engines[3];
    size_t n = dispatch(engines);
    verify(engines, n, dumping);
    if (timing)
        bench(engines, n);
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
