#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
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

/*
 * Scale n/d on [small/2^30, large/2^15]. Inputs range from 1 to
 * INT32_MAX. Every product fits in a signed 64-bit lane.
 *
 * In a rounding cell [lo,hi] take x in the same integer coordinates.
 * The common probability denominator w = hi - lo is at most 32768.
 * |lo|, |hi| <= 2048*w and w^2 <= 2^30, so each multiplication
 * (including a squared distance times a weight) is signed 32 x 32.
 */
enum { LEN = 256, SUB = 64, NORMAL = 65536, CAP = 65504 * 32768 };
typedef struct {
    int64_t small[LEN], large[LEN], n[LEN], d[LEN], floor[LEN];
    int64_t lo[LEN], x[LEN], hi[LEN];
} batch;

typedef struct {
    int64_t ok[LEN], first[LEN], variance[LEN], slack[LEN];
} results;

typedef void (*kernel)(const batch *, results *);

static void loss(const batch *b, results *r)
{
    for (int i = 0; i < LEN; ++i)
        r->ok[i] = (b->small[i] * b->n[i] >= b->floor[i] * b->d[i]) &
                   (b->large[i] * b->n[i] <= CAP * b->d[i]);
}

static void sr(const batch *b, results *r)
{
    for (int i = 0; i < LEN; ++i) {
        int64_t a = b->x[i] - b->lo[i], c = b->hi[i] - b->x[i];
        r->first[i] = c * b->lo[i] + a * b->hi[i];
        r->variance[i] = c * (a * a) + a * (c * c);
        r->slack[i] = (a + c) * (a + c) - 4 * a * c;
    }
}

#if X86
__attribute__((target("avx2")))
static void loss256(const batch *b, results *r)
{
    const __m256i cap = _mm256_set1_epi64x(CAP);
    for (int i = 0; i < LEN; i += 4) {
        __m256i n = _mm256_loadu_si256((const __m256i *)(b->n + i));
        __m256i d = _mm256_loadu_si256((const __m256i *)(b->d + i));
        __m256i m = _mm256_loadu_si256((const __m256i *)(b->small + i));
        __m256i M = _mm256_loadu_si256((const __m256i *)(b->large + i));
        __m256i f = _mm256_loadu_si256((const __m256i *)(b->floor + i));
        __m256i low = _mm256_cmpgt_epi64(_mm256_mul_epi32(f, d), _mm256_mul_epi32(m, n));
        __m256i high = _mm256_cmpgt_epi64(_mm256_mul_epi32(M, n), _mm256_mul_epi32(cap, d));
        __m256i ok = _mm256_andnot_si256(_mm256_or_si256(low, high), _mm256_set1_epi64x(1));
        _mm256_storeu_si256((__m256i *)(r->ok + i), ok);
    }
}

__attribute__((target("avx512f")))
static void loss512(const batch *b, results *r)
{
    const __m512i cap = _mm512_set1_epi64(CAP);
    for (int i = 0; i < LEN; i += 8) {
        __m512i n = _mm512_loadu_si512(b->n + i);
        __m512i d = _mm512_loadu_si512(b->d + i);
        __m512i m = _mm512_loadu_si512(b->small + i);
        __m512i M = _mm512_loadu_si512(b->large + i);
        __m512i f = _mm512_loadu_si512(b->floor + i);
        __mmask8 low = _mm512_cmpge_epi64_mask(_mm512_mul_epi32(m, n), _mm512_mul_epi32(f, d));
        __mmask8 high = _mm512_cmple_epi64_mask(_mm512_mul_epi32(M, n), _mm512_mul_epi32(cap, d));
        _mm512_storeu_si512(r->ok + i, _mm512_maskz_set1_epi64(low & high, 1));
    }
}

__attribute__((target("avx2")))
static void sr256(const batch *b, results *r)
{
    for (int i = 0; i < LEN; i += 4) {
        __m256i lo = _mm256_loadu_si256((const __m256i *)(b->lo + i));
        __m256i hi = _mm256_loadu_si256((const __m256i *)(b->hi + i));
        __m256i x = _mm256_loadu_si256((const __m256i *)(b->x + i));
        __m256i a = _mm256_sub_epi64(x, lo), c = _mm256_sub_epi64(hi, x);
        __m256i w = _mm256_sub_epi64(hi, lo);
        __m256i u = _mm256_add_epi64(_mm256_mul_epi32(c, lo), _mm256_mul_epi32(a, hi));
        __m256i v = _mm256_add_epi64(_mm256_mul_epi32(c, _mm256_mul_epi32(a, a)),
                                     _mm256_mul_epi32(a, _mm256_mul_epi32(c, c)));
        __m256i s = _mm256_sub_epi64(_mm256_mul_epi32(w, w),
                                     _mm256_slli_epi64(_mm256_mul_epi32(a, c), 2));
        _mm256_storeu_si256((__m256i *)(r->first + i), u);
        _mm256_storeu_si256((__m256i *)(r->variance + i), v);
        _mm256_storeu_si256((__m256i *)(r->slack + i), s);
    }
}

__attribute__((target("avx512f")))
static void sr512(const batch *b, results *r)
{
    for (int i = 0; i < LEN; i += 8) {
        __m512i lo = _mm512_loadu_si512(b->lo + i);
        __m512i hi = _mm512_loadu_si512(b->hi + i);
        __m512i x = _mm512_loadu_si512(b->x + i);
        __m512i a = _mm512_sub_epi64(x, lo), c = _mm512_sub_epi64(hi, x);
        __m512i w = _mm512_sub_epi64(hi, lo);
        __m512i u = _mm512_add_epi64(_mm512_mul_epi32(c, lo), _mm512_mul_epi32(a, hi));
        __m512i v = _mm512_add_epi64(_mm512_mul_epi32(c, _mm512_mul_epi32(a, a)),
                                     _mm512_mul_epi32(a, _mm512_mul_epi32(c, c)));
        __m512i s = _mm512_sub_epi64(_mm512_mul_epi32(w, w),
                                     _mm512_slli_epi64(_mm512_mul_epi32(a, c), 2));
        _mm512_storeu_si512(r->first + i, u);
        _mm512_storeu_si512(r->variance + i, v);
        _mm512_storeu_si512(r->slack + i, s);
    }
}
#endif

static const struct {
    const char *name;
    kernel scale, round;
} engines[] = {
    {"scalar", loss, sr},
#if X86
    {"AVX2", loss256, sr256},
    {"AVX512F", loss512, sr512},
#endif
};

/* Each pair gets both floors, each endpoint, its two neighbours,
 * unit scale and a further rational scale. */
static void scale_row(batch *b, int i, int j)
{
    int64_t group = j / 16;
    int64_t m = INT64_C(1) << (group % 31);
    int64_t M = INT64_C(1) << ((group / 31) % 31);
    m += (group * 371339) % m;
    M += (group * 970307) % M;
    if (M * 32768 < m)
        M = (m + 32767) / 32768;
    switch (group) {
    case 0: m = 512; M = 1 << 25; break;     /* 2^-21 .. 2^10 */
    case 1: m = 1; M = 1 << 25; break;       /* 2^-30 .. 2^10 */
    case 2: m = 64; M = 1; break;            /* 2^-24 .. 2^-15 */
    case 3: m = INT32_MAX; M = INT32_MAX; break;
    }
    b->small[i] = m;
    b->large[i] = M;
    b->floor[i] = (j & 8) ? NORMAL : SUB;
    int k = j % 8;
    if (k < 3) {
        b->n[i] = b->floor[i] + k - 1;
        b->d[i] = m;
    } else if (k < 6) {
        b->n[i] = (int64_t)CAP + k - 4;
        b->d[i] = M;
    } else if (k == 6) {
        b->n[i] = b->d[i] = 1;
    } else {
        b->n[i] = group ? INT32_MAX - group : 2047;
        b->d[i] = group ? 1 + group * 100003 : 32;
    }
}

enum {
    BF_CELLS = 0x7f7f, FP_CELLS = 0x7bff, CELLS = 2 * (BF_CELLS + FP_CELLS),
    GRID = 32768, ROWS = CELLS + (GRID + 1) + 3
};
_Static_assert(ROWS % LEN == 0, "incomplete batch");

/* Divide out the local ULP, then subdivide it into w steps. For each
 * positive interval [m,m+1] also cover its reflection [-m-1,-m]. */
static int fill(batch *b, int start)
{
    for (int i = 0; i < LEN; ++i) {
        int j = start + i;
        scale_row(b, i, j);
        int64_t m, w, p;
        if (j < CELLS) {
            int code = j / 2;
            int hidden = code < BF_CELLS ? 128 : 1024;
            if (code >= BF_CELLS)
                code -= BF_CELLS;
            m = code < hidden ? code : hidden + code % hidden;
            if (j & 1)
                m = -1 - m;
            w = 2 + (j * INT64_C(16381)) % (GRID - 1);
            p = 1 + (j * INT64_C(7919)) % (w - 1);
        } else if (j <= CELLS + GRID) {
            m = -2047;
            w = GRID;
            p = j - CELLS;
        } else {
            m = 2046;
            w = GRID;
            p = (j - CELLS - GRID - 1) * (GRID / 2);
        }
        if (b->small[i] < 1 || b->small[i] > INT32_MAX ||
            b->large[i] < 1 || b->large[i] > INT32_MAX ||
            b->small[i] > b->large[i] * 32768 ||
            b->n[i] < 1 || b->n[i] > INT32_MAX ||
            b->d[i] < 1 || b->d[i] > INT32_MAX ||
            m < -2048 || m > 2047 || w < 1 || w > GRID || p < 0 || p > w) {
            fprintf(stderr, "invalid arithmetic inputs at row %d\n", j);
            return 1;
        }
        b->lo[i] = m * w;
        b->hi[i] = (m + 1) * w;
        b->x[i] = b->lo[i] + p;
    }
    return 0;
}

/* Test integer scale bounds by division. Check the SR distribution by
 * closed forms for its first moment, variance and squared imbalance. */
static int valid(const batch *b, const results *r, int i)
{
    int64_t m = b->small[i], M = b->large[i];
    int64_t lower = (b->floor[i] * b->d[i] + m - 1) / m;
    int64_t upper = (CAP * b->d[i]) / M;
    int64_t w = b->hi[i] - b->lo[i], x = b->x[i];
    int64_t skew = b->lo[i] + b->hi[i] - 2 * x;
    return r->ok[i] == (lower <= b->n[i] && b->n[i] <= upper) &&
           r->first[i] == w * x &&
           r->variance[i] == w * (x - b->lo[i]) * (b->hi[i] - x) &&
           r->slack[i] == skew * skew && 4 * r->variance[i] <= w * w * w;
}

int check_math(int level)
{
    if ((unsigned)level >= sizeof engines / sizeof *engines)
        return 1;
    batch b;
    results r;
    int accepted = 0;
    for (int start = 0; start < ROWS; start += LEN) {
        if (fill(&b, start))
            return 1;
        for (int e = 0; e <= level; ++e) {
            memset(&r, 0xa5, sizeof r);
            engines[e].scale(&b, &r);
            engines[e].round(&b, &r);
            for (int i = 0; i < LEN; ++i) {
                if (!valid(&b, &r, i)) {
                    fprintf(stderr, "%s arithmetic mismatch at row %d\n", engines[e].name, start + i);
                    return 1;
                }
                if (!e)
                    accepted += (int)r.ok[i];
            }
            /* Group zero admits 1/8 and 2047/32 at the subnormal floor.
             * Its normal window and group one's subnormal window are empty:
             * the lower endpoint violates the cap in each case. */
            if (!start && (!r.ok[1] || !r.ok[7] || r.ok[9] || r.ok[17])) {
                fputs("loss-scale endpoint mismatch\n", stderr);
                return 1;
            }
        }
    }
    printf("math scales=%d admissible=%d sr=%d signed_cells=%d differing_bits=0\n",
           ROWS, accepted, ROWS, CELLS);
    return 0;
}

int mutate_math(int level)
{
    if ((unsigned)level >= sizeof engines / sizeof *engines)
        return 1;
    batch b;
    results r;
    if (fill(&b, 0))
        return 1;
    int total = 0;
    for (int e = 0; e <= level; ++e) {
        memset(&r, 0xa5, sizeof r);
        engines[e].scale(&b, &r);
        engines[e].round(&b, &r);
        int64_t *fields[] = {r.ok, r.first, r.variance, r.slack};
        for (int i = 0; i < LEN; ++i) {
            if (!valid(&b, &r, i))
                return 1;
            for (int f = 0; f < 4; ++f) {
                int64_t *cell = &fields[f][i];
                uint64_t original;
                memcpy(&original, cell, sizeof original);
                for (int bit = 0; bit < 64; ++bit) {
                    uint64_t damaged = original ^ (UINT64_C(1) << bit);
                    memcpy(cell, &damaged, sizeof damaged);
                    if (valid(&b, &r, i)) {
                        fprintf(stderr, "%s accepted corrupt field %d lane %d bit %d\n",
                                engines[e].name, f, i, bit);
                        return 1;
                    }
                    ++total;
                }
                memcpy(cell, &original, sizeof original);
            }
        }
    }
    int expected = (level + 1) * LEN * 4 * 64;
    printf("math mutations rejected=%d/%d\n", total, expected);
    return total != expected;
}

static int64_t now_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return t.tv_sec * INT64_C(1000000000) + t.tv_nsec;
}

static int compare(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

int bench_math(int level)
{
    if ((unsigned)level >= sizeof engines / sizeof *engines)
        return 1;
    enum { SAMPLES = 9, RUNS = 4096 };
    batch b;
    results r;
    if (fill(&b, 7 * LEN))
        return 1;
    for (int op = 0; op < 2; ++op) {
        int64_t elapsed[3][SAMPLES];
        for (int j = 0; j < SAMPLES; ++j) {
            for (int k = 0; k <= level; ++k) {
                int e = (k + j) % (level + 1);
                engines[e].scale(&b, &r);
                engines[e].round(&b, &r);
                kernel volatile fn = op ? engines[e].round : engines[e].scale;
                int64_t t = now_ns();
                for (int n = 0; n < RUNS; ++n)
                    fn(&b, &r);
                elapsed[e][j] = now_ns() - t;
                if (elapsed[e][j] <= 0)
                    return 1;
                for (int i = 0; i < LEN; ++i)
                    if (!valid(&b, &r, i))
                        return 1;
            }
        }
        double base = 0;
        for (int e = 0; e <= level; ++e) {
            qsort(elapsed[e], SAMPLES, sizeof(int64_t), compare);
            double median = (double)elapsed[e][SAMPLES / 2] / (RUNS * LEN);
            if (!e)
                base = median;
            printf("bench %-10s %-8s %.3f ns/row %.2fx\n", op ? "sr" : "loss",
                   engines[e].name, median, base / median);
        }
    }
    return 0;
}
