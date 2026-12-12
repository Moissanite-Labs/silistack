/* Exact, bounded integer certificates. No input files or global ISA flags. */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(SCALAR_ONLY)
#include <immintrin.h>
#define HAVE_TARGETS 1
#else
#define HAVE_TARGETS 0
#endif

enum { CASES = 2051, MAX_C = 16, FAULTS = 14 };

/* Bounds include the test faults. For D_i = 2^i (one-based), each ungated
   transition is a signed partial permutation. The impulse formula gives
   |B_ij| <= 8 D_i / D_j; allow 9 for a unit perturbation. The scaled lower
   factor is at most 4 D_i / D_j, so the triangular product stays below
   20 million in magnitude. For |x|<=3, |S0|<=1 each component of delta_i
   is bounded by 45 i D_i. Even a two-term readout of the reconstructed
   state is bounded by 2 (1 + 45 * 136) 65536 < 2^30. The direct state has
   entries bounded by (1 + 6 i) D_i. Gram products use |8H_ab|<=392.
   For memory, one write takes a row bound M to at most 8 M + 4 * 4^i
   after i previous writes, hence M<=31744 and recall magnitude<=126976. */

/* Structure of arrays. The three extra cases exercise the scalar tail. */
typedef int32_t Batch[CASES];
typedef struct {
    Batch direction[4], numerator;
    Batch memory_key[4][4], memory_value[5][2];
    Batch start[2][2], key[MAX_C][2], value[MAX_C][2], query[MAX_C][2];
    Batch step[MAX_C], gate[MAX_C], triangular[MAX_C][MAX_C];
} Inputs;

typedef struct {
    Batch eigenvalue, stable, reflection, gram_error[4][4];
    Batch recalled[2][4][2], recall_error[2][4][2];
    Batch tri_error[MAX_C][MAX_C];
    Batch sequential[MAX_C][2][2], chunk[MAX_C][2][2];
    Batch seq_read[MAX_C][2], wy_read[MAX_C][2];
} Results;

static Inputs in;
static Results out, expected;

#define KERNEL scalar
#define TARGET
#define LANES 1
#define V int32_t
#define NUM(x) ((int32_t)(x))
#define LOAD(p) (*(p))
#define STORE(p, x) (*(p) = (x))
#define ADD(a, b) ((a) + (b))
#define SUB(a, b) ((a) - (b))
#define MUL(a, b) ((a) * (b))
#define EQ(a, b) ((a) == (b))
#define GT(a, b) ((a) > (b))
#include "kernel.h"

#if HAVE_TARGETS
#define KERNEL avx2
#define TARGET __attribute__((target("avx2")))
#define LANES 8
#define V __m256i
#define NUM(x) _mm256_set1_epi32(x)
#define LOAD(p) _mm256_loadu_si256((const __m256i_u *)(p))
#define STORE(p, x) _mm256_storeu_si256((__m256i_u *)(p), (x))
#define ADD _mm256_add_epi32
#define SUB _mm256_sub_epi32
#define MUL _mm256_mullo_epi32
#define EQ(a, b) _mm256_srli_epi32(_mm256_cmpeq_epi32((a), (b)), 31)
#define GT(a, b) _mm256_srli_epi32(_mm256_cmpgt_epi32((a), (b)), 31)
#include "kernel.h"

#define KERNEL avx512f
#define TARGET __attribute__((target("avx512f")))
#define LANES 16
#define V __m512i
#define NUM(x) _mm512_set1_epi32(x)
#define LOAD _mm512_loadu_si512
#define STORE _mm512_storeu_si512
#define ADD _mm512_add_epi32
#define SUB _mm512_sub_epi32
#define MUL _mm512_mullo_epi32
#define EQ(a, b) _mm512_maskz_set1_epi32(_mm512_cmpeq_epi32_mask((a), (b)), 1)
#define GT(a, b) _mm512_maskz_set1_epi32(_mm512_cmpgt_epi32_mask((a), (b)), 1)
#include "kernel.h"
#endif

static void fail(const char *reason)
{
    fprintf(stderr, "native verification failed: %s\n", reason);
    exit(EXIT_FAILURE);
}

/* The reference is a separate implementation. It uses int64_t even for the
   products, checks each narrowing, and never calls the batched kernel. */
static int32_t narrow(int64_t value)
{
    if (value > INT32_MAX || value < INT32_MIN)
        fail("reference range exceeded");
    return (int32_t)value;
}

static uint32_t sample(void)
{
    static uint32_t state = UINT32_C(0x6a09e667);
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int sign(void)
{
    return (sample() & 1u) ? 1 : -1;
}

/* Interleave exact boundaries with arbitrary small dyadics. Random
   signed rows and columns preserve the orthogonality of the four keys. */
static void generate(int n)
{
    int fixture = n < 16;
    if (fixture || n % 5 != 0) {
        static const int beta[] = {0, 4, 8, 16, 17, -1};
        in.numerator[n] = fixture ? 16 : beta[n % 6];
        in.direction[0][n] = sign();
    } else {
        in.numerator[n] = (int)(sample() % 28) - 3;
        in.direction[0][n] = sign();
        for (int a = 1; a < 4; ++a)
            in.direction[a][n] = (int)(sample() % 9) - 4;
    }
    int column[4];
    for (int a = 0; a < 4; ++a)
        column[a] = sign();
    for (int i = 0; i < 4; ++i) {
        int row = sign();
        for (int a = 0; a < 4; ++a) {
            int cross = i & a;
            int base = cross == 1 || cross == 2 ? -1 : 1;
            in.memory_key[i][a][n] = base * row * column[a];
        }
    }
    for (int i = 0; i < 5; ++i)
        for (int a = 0; a < 2; ++a) {
            int magnitude = 1 + (int)(sample() % 4);
            in.memory_value[i][a][n] = sign() * magnitude;
        }
    in.memory_value[4][0][n] = -in.memory_value[0][0][n];

    for (int a = 0; a < 2; ++a)
        for (int d = 0; d < 2; ++d)
            in.start[a][d][n] = sign();
    for (int i = 0; i < MAX_C; ++i) {
        int dense = (sample() & 1u) != 0;
        int axis = (int)(sample() & 1u);
        in.step[i][n] = sample() % 13 == 0 ? 0 : dense ? 1 : 1 + (int)(sample() & 1u);
        in.gate[i][n] = 1 + (int)(sample() & 1u);
        for (int d = 0; d < 2; ++d) {
            in.key[i][d][n] = dense || d == axis ? sign() : 0;
            in.query[i][d][n] = sign();
            in.value[i][d][n] = (int)(sample() % 7) - 3;
        }
    }
    if (fixture) {
        in.gate[0][n] = 1;
        in.step[0][n] = 1;
        in.key[0][0][n] = 1;
        in.key[0][1][n] = 0;
        in.value[0][0][n] = 3;
    }
}

/* Response to a unit impulse at j. Starting with b_j u_j, propagate
   through the intervening transitions. The negative prediction at i
   gives B_ij directly, without a triangular solve or a decay matrix. */
static void impulse(int n, int count)
{
    for (int j = 0; j < count; ++j) {
        int64_t b = in.step[j][n];
        int64_t x = b * in.key[j][0][n], y = b * in.key[j][1][n];
        in.triangular[j][j][n] = narrow(b);
        for (int i = j + 1; i < count; ++i) {
            int64_t a = in.gate[i][n], p = in.key[i][0][n], q = in.key[i][1][n];
            int64_t correction = -a * in.step[i][n] * (x * p + y * q);
            in.triangular[i][j][n] = narrow(correction);
            x = a * x + correction * p;
            y = a * y + correction * q;
        }
    }
}

static void reference(int n, int count)
{
    int64_t numerator = in.numerator[n], norm = 0;
    for (int a = 0; a < 4; ++a) {
        int64_t x = in.direction[a][n];
        norm += x * x;
    }
    int64_t z = numerator * norm;
    expected.eigenvalue[n] = narrow(8 - z);
    expected.stable[n] = z >= 0 && z <= 16;
    expected.reflection[n] = z == 16;
    for (int a = 0; a < 4; ++a)
        for (int d = 0; d < 4; ++d)
            expected.gram_error[a][d][n] =
                narrow(numerator * (z - 16) * in.direction[a][n] * in.direction[d][n]);

    for (int slot = 0; slot < 4; ++slot)
        for (int a = 0; a < 2; ++a) {
            expected.recalled[0][slot][a][n] = 256 * in.memory_value[slot][a][n];
            int final = slot == 0 ? 4 : slot;
            expected.recalled[1][slot][a][n] = 1024 * in.memory_value[final][a][n];
        }

    /* Materialize the full 2 x 2 transition. Use row times matrix
       rather than the prediction-error update or WY reconstruction. */
    for (int a = 0; a < 2; ++a) {
        int64_t x = in.start[a][0][n], y = in.start[a][1][n];
        for (int i = 0; i < count; ++i) {
            int64_t p = in.key[i][0][n], q = in.key[i][1][n];
            int64_t b = in.step[i][n], g = in.gate[i][n];
            int64_t h00 = 1 - b * p * p, h11 = 1 - b * q * q, h01 = -b * p * q;
            int64_t write = b * (INT64_C(2) << i) * in.value[i][a][n];
            int64_t nx = g * (x * h00 + y * h01) + write * p;
            int64_t ny = g * (x * h01 + y * h11) + write * q;
            x = nx;
            y = ny;
            expected.sequential[i][a][0][n] = expected.chunk[i][a][0][n] = narrow(x);
            expected.sequential[i][a][1][n] = expected.chunk[i][a][1][n] = narrow(y);
            expected.seq_read[i][a][n] = expected.wy_read[i][a][n] =
                narrow(x * in.query[i][0][n] + y * in.query[i][1][n]);
        }
    }
}

typedef struct {
    const char *name;
    void (*run)(int, int);
} Engine;

static int dispatch(Engine engines[3])
{
    int used = 0;
    engines[used++] = (Engine){"scalar", scalar};
#if HAVE_TARGETS
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[used++] = (Engine){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[used++] = (Engine){"avx512f", avx512f};
#endif
    return used;
}

/* Pre-fill every active result with an impossible value. Missing stores
   must fail, even where the mathematical certificate is entirely zero. */
static void prepare(int count)
{
    memset(&out, 0, sizeof out);
#define POISON(field) memset(out.field, 0xa5, sizeof out.field)
    POISON(eigenvalue);
    POISON(stable);
    POISON(reflection);
    POISON(gram_error);
    POISON(recalled);
    POISON(recall_error);
    for (int i = 0; i < count; ++i) {
        POISON(sequential[i]);
        POISON(chunk[i]);
        POISON(seq_read[i]);
        POISON(wy_read[i]);
        for (int j = 0; j < count; ++j)
            POISON(tri_error[i][j]);
    }
#undef POISON
}

static void compare(const Engine *engine, int count)
{
    if (memcmp(&out, &expected, sizeof out) == 0)
        return;
    const unsigned char *p = (const unsigned char *)&out;
    const unsigned char *q = (const unsigned char *)&expected;
    size_t byte = 0;
    while (byte < sizeof out && p[byte] == q[byte])
        ++byte;
    fprintf(stderr, "%s, C=%d, first differing byte=%zu\n", engine->name, count, byte);
    fail("reference mismatch");
}

/* Inject faults into distinct lanes in one pass. Require each particular
   witness to change against the original reference, then restore the batch.
   Lane CASES-1 exercises the cleanup path in both vector implementations. */
static int mutations(const Engine *engine)
{
    static Inputs backup;
    backup = in;
    in.numerator[0] = 17;
    in.direction[1][1] = 1;
    for (int a = 0; a < 4; ++a)
        in.memory_key[0][a][2] = 0;
    in.memory_value[3][1][3] *= -1;
    in.memory_value[4][0][4] *= -1;
    in.triangular[0][0][5]++;
    in.triangular[1][0][6]++;
    in.triangular[0][1][7]++;
    in.gate[0][8] = 2;
    in.key[0][1][9] = 1;
    in.value[0][0][10] = 2;
    in.query[0][0][11] = 0;
    in.start[0][1][12] *= -1;
    in.triangular[15][15][CASES - 1]++;
    engine->run(MAX_C, 0);
    int killed = 0;
#define DETECT(field) do { \
        if (out.field == expected.field) fail("undetected mutation: " #field); \
        ++killed; \
    } while (0)
    DETECT(stable[0]);
    DETECT(gram_error[0][1][1]);
    DETECT(recall_error[0][0][0][2]);
    DETECT(recalled[0][3][1][3]);
    DETECT(recalled[1][0][0][4]);
    DETECT(tri_error[0][0][5]);
    DETECT(tri_error[1][0][6]);
    DETECT(tri_error[0][1][7]);
    DETECT(sequential[0][0][1][8]);
    DETECT(chunk[0][0][0][9]);
    DETECT(chunk[0][0][0][10]);
    DETECT(wy_read[0][0][11]);
    DETECT(sequential[0][0][1][12]);
    DETECT(tri_error[15][15][CASES - 1]);
#undef DETECT
    if (killed != FAULTS)
        fail("mutation coverage");
    in = backup;
    prepare(MAX_C);
    engine->run(MAX_C, 0);
    compare(engine, MAX_C);
    return killed;
}

/* Median CPU time for one full batch, after verification and warmup.
   No data generation, comparisons, or I/O in timed regions. */
static double benchmark(const Engine *engine)
{
    enum { SAMPLES = 7, REPEATS = 8 };
    double samples[SAMPLES];
    engine->run(MAX_C, 0);
    for (int i = 0; i < SAMPLES; ++i) {
        clock_t start = clock();
        for (int r = 0; r < REPEATS; ++r)
            engine->run(MAX_C, 0);
        clock_t end = clock();
        if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start)
            fail("CPU timer unavailable or resolution too low");
        compare(engine, MAX_C);
        double time = (double)(end - start) / CLOCKS_PER_SEC / REPEATS;
        int j = i;
        while (j > 0 && samples[j - 1] > time) {
            samples[j] = samples[j - 1];
            --j;
        }
        samples[j] = time;
    }
    return samples[SAMPLES / 2];
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0)) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    Engine engines[3];
    int used = dispatch(engines);
    for (int n = 0; n < CASES; ++n) {
        generate(n);
        impulse(n, MAX_C);
    }
    for (int count = 1; count <= MAX_C; count *= 2) {
        memset(&expected, 0, sizeof expected);
        for (int n = 0; n < CASES; ++n)
            reference(n, count);
        for (int e = 0; e < used; ++e) {
            prepare(count);
            engines[e].run(count, 0);
            compare(&engines[e], count);
        }
    }
    printf("native cases=%d chunks=1,2,4,8,16 engines=%d dispatch=%s\n",
           CASES, used, engines[used - 1].name);
    for (int e = 0; e < used; ++e) {
        int killed = mutations(&engines[e]);
        printf("native %s differing_bits=0 mutations=%d/%d\n",
               engines[e].name, killed, FAULTS);
    }
    if (argc == 2) {
        double base = 0;
        for (int e = 0; e < used; ++e) {
            double elapsed = benchmark(&engines[e]);
            if (e == 0)
                base = elapsed;
            printf("bench %s cases=%d C=%d median_ms=%.3f speedup=%.2fx\n",
                   engines[e].name, CASES, MAX_C, elapsed * 1000, base / elapsed);
        }
    }
    return EXIT_SUCCESS;
}
