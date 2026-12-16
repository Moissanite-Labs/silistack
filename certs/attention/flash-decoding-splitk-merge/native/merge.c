#include "engine.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86 1
#else
#define HAVE_X86 0
#endif

/* A lane represents one independent query. Mass and first moments have
 * 40 fractional bits at the lane's peak. Since the exponent span is 40,
 * every rescaling, including every intermediate right shift, is exact.
 * Each absolute sum is bounded by 96 * 4 * 127 * 2^40 < 2^56. */
enum {
    ROWS = 256, MAX_PARTS = 64, TOKENS = 96, DIM = 3,
    LOW = -20, HIGH = 20, EMPTY = LOW - 1, FRAC = HIGH - LOW,
    PEAK = 0, MASS = 1, MOMENT = 2, FIELDS = MOMENT + DIM
};
_Static_assert(ROWS % 8 == 0, "incomplete lane group");
typedef struct { _Alignas(64) int64_t field[FIELDS][ROWS]; } Pack;
typedef void (*Join)(Pack *, const Pack *, const Pack *);

/* The output may alias the left input. The smallest possible peak is
 * reserved for zero mass. No division or special case for empty lanes. */
static int64_t down(int64_t x, int64_t n)
{
#if (-INT64_C(2) >> 1) == -1
    return x >> n;
#else
    return x < 0 ? -((-x) >> n) : x >> n;
#endif
}

static void scalar(Pack *out, const Pack *a, const Pack *b)
{
    for (int i = 0; i < ROWS; ++i) {
        int64_t x = a->field[PEAK][i], y = b->field[PEAK][i];
        int64_t m = x > y ? x : y;
        out->field[PEAK][i] = m;
        for (int f = MASS; f < FIELDS; ++f)
            out->field[f][i] = down(a->field[f][i], m - x)
                             + down(b->field[f][i], m - y);
    }
}

#if HAVE_X86
__attribute__((target("avx2")))
static void avx2(Pack *out, const Pack *a, const Pack *b)
{
    const __m256i bias = _mm256_set1_epi64x(INT64_MIN);
    for (int i = 0; i < ROWS; i += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)&a->field[PEAK][i]);
        __m256i y = _mm256_loadu_si256((const __m256i *)&b->field[PEAK][i]);
        __m256i m = _mm256_blendv_epi8(y, x, _mm256_cmpgt_epi64(x, y));
        __m256i dx = _mm256_sub_epi64(m, x), dy = _mm256_sub_epi64(m, y);
        _mm256_storeu_si256((__m256i *)&out->field[PEAK][i], m);

        /* Emulate arithmetic right shift by translating each signed lane
         * to unsigned order and subtracting the shifted bias. Intrinsic
         * additions and subtractions wrap modulo 2^64. */
        __m256i offset = _mm256_add_epi64(_mm256_srlv_epi64(bias, dx),
                                          _mm256_srlv_epi64(bias, dy));
        for (int f = MASS; f < FIELDS; ++f) {
            __m256i u = _mm256_loadu_si256((const __m256i *)&a->field[f][i]);
            __m256i v = _mm256_loadu_si256((const __m256i *)&b->field[f][i]);
            u = _mm256_srlv_epi64(_mm256_xor_si256(u, bias), dx);
            v = _mm256_srlv_epi64(_mm256_xor_si256(v, bias), dy);
            __m256i z = _mm256_sub_epi64(_mm256_add_epi64(u, v), offset);
            _mm256_storeu_si256((__m256i *)&out->field[f][i], z);
        }
    }
}

__attribute__((target("avx512f")))
static void avx512(Pack *out, const Pack *a, const Pack *b)
{
    for (int i = 0; i < ROWS; i += 8) {
        __m512i x = _mm512_loadu_si512(&a->field[PEAK][i]);
        __m512i y = _mm512_loadu_si512(&b->field[PEAK][i]);
        __m512i m = _mm512_max_epi64(x, y);
        __m512i dx = _mm512_sub_epi64(m, x), dy = _mm512_sub_epi64(m, y);
        _mm512_storeu_si512(&out->field[PEAK][i], m);
        for (int f = MASS; f < FIELDS; ++f) {
            __m512i u = _mm512_loadu_si512(&a->field[f][i]);
            __m512i v = _mm512_loadu_si512(&b->field[f][i]);
            __m512i z = _mm512_add_epi64(_mm512_srav_epi64(u, dx),
                                          _mm512_srav_epi64(v, dy));
            _mm512_storeu_si512(&out->field[f][i], z);
        }
    }
}
#endif

typedef struct { const char *name; Join join; } Path;

static int paths(Path *list)
{
    int n = 0;
    list[n++] = (Path){"scalar", scalar};
#if HAVE_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        list[n++] = (Path){"AVX2", avx2};
    else
        puts("merge AVX2 skipped (unsupported)");
    if (__builtin_cpu_supports("avx512f"))
        list[n++] = (Path){"AVX-512F", avx512};
    else
        puts("merge AVX-512F skipped (unsupported)");
#else
    puts("merge AVX2 and AVX-512F skipped (unsupported)");
#endif
    return n;
}

static Pack parts[MAX_PARTS], level[MAX_PARTS / 2], expected, actual;

typedef struct { int part, exponent, factor, value[DIM]; } Token;

static uint32_t draw(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

/* Every input shape includes a singleton sink, equal peaks, mixed signs,
 * strided and tail blocks, a causal prefix, masked lanes and empty sets. */
static int tokens(Token *dst, int p, int row, int trial)
{
    uint32_t state = 1u + (uint32_t)((p * 8 + trial) * ROWS + row);
    int n = p + (int)(draw(&state) % (TOKENS - p + 1));
    if (row % 8 == 0)
        n = TOKENS;
    if (row % 8 == 1)
        n = (TOKENS / p) * p;
    int live = 0;
    for (int j = 0; j < n; ++j) {
        Token t;
        t.exponent = LOW + (int)(draw(&state) % (FRAC + 1));
        t.factor = 1 + (int)(draw(&state) % 4);
        for (int k = 0; k < DIM; ++k)
            t.value[k] = (int)(draw(&state) % 255) - 127;
        switch (row % 8) {
        case 0:
            t.part = j == 0 || p == 1 ? 0 : 1 + (j - 1) % (p - 1);
            t.exponent = j == 0 ? HIGH : LOW;
            break;
        case 1:
            t.part = j * p / n;
            break;
        case 2:
            t.part = j / (n / p);
            if (t.part >= p)
                t.part = p - 1;
            break;
        case 3:
            t.part = j % p;
            t.exponent = 0;
            break;
        case 4:
            t.part = (5 * j + trial) % p;
            break;
        case 5:
            if (j >= n / 2)
                continue;
            t.part = j * p / n;
            break;
        case 6:
            if (row == 6 || j % 2)
                continue;
            t.part = j % p;
            break;
        default:
            t.part = (int)(draw(&state) % p);
        }
        dst[live++] = t;
    }
    return live;
}

/* Direct reference uses a single global lattice of 2^LOW units.
 * It never reads the partition labels or performs an online merge. */
static void unsplit(const Token *t, int count, int row)
{
    int peak = EMPTY;
    int64_t mass = 0, sums[DIM] = {0};
    for (int j = 0; j < count; ++j) {
        int64_t w = (int64_t)t[j].factor << (t[j].exponent - LOW);
        if (t[j].exponent > peak)
            peak = t[j].exponent;
        mass += w;
        for (int k = 0; k < DIM; ++k)
            sums[k] += w * t[j].value[k];
    }
    int64_t scale = INT64_C(1) << (HIGH - peak);
    expected.field[PEAK][row] = peak;
    expected.field[MASS][row] = scale * mass;
    for (int k = 0; k < DIM; ++k)
        expected.field[MOMENT + k][row] = scale * sums[k];
}

static void prepare(int p, int trial)
{
    memset(parts, 0, (size_t)p * sizeof *parts);
    for (int i = 0; i < ROWS; ++i) {
        Token t[TOKENS];
        int count = tokens(t, p, i, trial);
        unsplit(t, count, i);
        for (int b = 0; b < p; ++b)
            parts[b].field[PEAK][i] = EMPTY;
        for (int j = 0; j < count; ++j) {
            int64_t *peak = &parts[t[j].part].field[PEAK][i];
            if (t[j].exponent > *peak)
                *peak = t[j].exponent;
        }
        for (int j = 0; j < count; ++j) {
            Pack *part = &parts[t[j].part];
            int64_t shift = FRAC + t[j].exponent - part->field[PEAK][i];
            int64_t w = (int64_t)t[j].factor << shift;
            part->field[MASS][i] += w;
            for (int k = 0; k < DIM; ++k)
                part->field[MOMENT + k][i] += w * t[j].value[k];
        }
    }
}

static void flat(Join join, int p, int reverse)
{
    if (p == 1) {
        actual = parts[0];
        return;
    }
    int start = reverse ? p - 1 : 0, step = reverse ? -1 : 1;
    join(&actual, &parts[start], &parts[start + step]);
    for (int b = 2; b < p; ++b)
        join(&actual, &actual, &parts[start + step * b]);
}

static void tree(Join join, int p)
{
    const Pack *src = parts;
    for (; p > 1; p /= 2) {
        for (int b = 0; b < p; b += 2)
            join(&level[b / 2], &src[b], &src[b + 1]);
        src = level;
    }
    actual = src[0];
}

static int differing_bits(void)
{
    int bits = 0;
    for (int f = 0; f < FIELDS; ++f)
        for (int i = 0; i < ROWS; ++i) {
            uint64_t x = (uint64_t)actual.field[f][i] ^ (uint64_t)expected.field[f][i];
            while (x) {
                x &= x - 1;
                ++bits;
            }
        }
    return bits;
}

/* Flip each bit of each output field, then alter three upstream states.
 * The singleton's peak and the identity sentinel have known locations. */
static int mutations(Join join)
{
    prepare(16, 0);
    tree(join, 16);
    if (differing_bits())
        return 0;
    int caught = 0;
    for (int f = 0; f < FIELDS; ++f)
        for (int b = 0; b < 64; ++b) {
            int row = (64 * f + b) % ROWS;
            int64_t mask = b == 63 ? INT64_MIN : INT64_C(1) << b;
            actual.field[f][row] ^= mask;
            caught += differing_bits() == 1;
            actual.field[f][row] ^= mask;
        }
    --parts[0].field[PEAK][0];
    flat(join, 16, 0);
    caught += differing_bits() > 0;
    ++parts[0].field[PEAK][0];

    parts[0].field[PEAK][6] = 0;
    parts[0].field[MASS][6] = INT64_C(1) << FRAC;
    tree(join, 16);
    caught += differing_bits() > 0;
    parts[0].field[PEAK][6] = EMPTY;
    parts[0].field[MASS][6] = 0;

    for (int f = 0; f < FIELDS; ++f)
        parts[0].field[f][0] = f == PEAK ? EMPTY : 0;
    flat(join, 16, 1);
    caught += differing_bits() > 0;
    return caught;
}

int check_merge(void)
{
    enum { FAULTS = FIELDS * 64 + 3 };
    Path list[3];
    int count = paths(list);
    for (int k = 0; k < count; ++k) {
        int rows = 0, bits = 0;
        for (int p = 1; p <= MAX_PARTS; p *= 2)
            for (int trial = 0; trial < 8; ++trial) {
                prepare(p, trial);
                flat(list[k].join, p, 0);
                bits += differing_bits();
                flat(list[k].join, p, 1);
                bits += differing_bits();
                tree(list[k].join, p);
                bits += differing_bits();
                rows += ROWS;
            }
        int caught = mutations(list[k].join);
        printf("merge %s rows=%d folds=%d differing_bits=%d mutations=%d/%d\n",
               list[k].name, rows, 3 * rows, bits, caught, FAULTS);
        if (bits || caught != FAULTS)
            return 1;
    }
    return 0;
}

/* Time 15 packed joins per flat fold, excluding token preparation and
 * comparison. Read a rotating lane to keep the measured work observable. */
int bench_merge(void)
{
    enum { P = 16, REPEAT = 1024, TRIALS = 7 };
    volatile uint64_t sink = 0;
    Path list[3];
    int count = paths(list);
    prepare(P, 0);
    double baseline = 0;
    for (int k = 0; k < count; ++k) {
        Join volatile invoke = list[k].join;
        double samples[TRIALS];
        flat(invoke, P, 0);
        if (differing_bits())
            return 1;
        for (int t = 0; t < TRIALS; ++t) {
            double start = seconds();
            for (int i = 0; i < REPEAT; ++i) {
                flat(invoke, P, 0);
                sink ^= (uint64_t)actual.field[i % FIELDS][i % ROWS];
            }
            double ns = (seconds() - start) * 1e9 / (REPEAT * ROWS * (P - 1));
            if (!(ns > 0) || differing_bits())
                return 1;
            int j = t;
            while (j && samples[j - 1] > ns) {
                samples[j] = samples[j - 1];
                --j;
            }
            samples[j] = ns;
        }
        double median = samples[TRIALS / 2];
        if (k == 0)
            baseline = median;
        printf("bench merge %s p=%d median7=%.3f ns/pair speedup=%.2fx\n",
               list[k].name, P, median, baseline / median);
    }
    (void)sink;
    return 0;
}
