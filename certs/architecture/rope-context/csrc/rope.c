#include "rope.h"

#if !defined(ROPE_SCALAR_ONLY) && (defined(__x86_64__) || defined(__i386__)) \
    && (defined(__GNUC__) || defined(__clang__))
#define ROPE_X86 1
#include <immintrin.h>
#endif

int rope_supported(int isa)
{
    switch (isa) {
    case ROPE_AUTO:
    case ROPE_SCALAR:
        return 1;
#ifdef ROPE_X86
    case ROPE_AVX2:
        return __builtin_cpu_supports("avx2") != 0;
    case ROPE_AVX512F:
        return __builtin_cpu_supports("avx512f") != 0;
#endif
    default:
        return 0;
    }
}

struct batch {
    size_t d, count;
    const int32_t *q, *k, *cm, *cn;
};

static int valid(const struct batch *b, const int32_t *rq,
                 const int32_t *rk, const int64_t *scores)
{
    return b->d >= 2 && b->d <= 4096 && b->d % 2 == 0 && b->count > 0 &&
           b->count <= SIZE_MAX / sizeof(int32_t) / b->d &&
           b->q && b->k && b->cm && b->cn && rq && rk && scores;
}

/* Unsigned offsets are defined even at INT32_MIN. Preflight the entire batch
 * before writing results. This loop is independent of pair boundaries. */
static inline int in_range(const struct batch *b)
{
    unsigned bad = 0;
    for (size_t i = 0; i < b->d * b->count; ++i) {
        bad |= ((uint32_t)b->q[i] + 32767u > 65534u);
        bad |= ((uint32_t)b->k[i] + 32767u > 65534u);
        bad |= ((uint32_t)b->cm[i] + 16384u > 32768u);
        bad |= ((uint32_t)b->cn[i] + 16384u > 32768u);
    }
    return !bad;
}

/* |numerator| <= 2*32767*16384. Even after adding the rounding bias the
 * value fits int32_t. |coordinate| <= 65534 and 4096*65534^2 < 2^44. */
static inline int32_t rounded(int32_t v)
{
    /* Offset to make the right shift portable for negative inputs. */
    const int32_t offset = 1 << 30;
    return ((v + offset + 8192 - (v < 0)) >> 14) - (offset >> 14);
}

static inline void rotate_pair(const int32_t *x, const int32_t *cs, int32_t *r)
{
    r[0] = rounded(x[0] * cs[0] - x[1] * cs[1]);
    r[1] = rounded(x[0] * cs[1] + x[1] * cs[0]);
}

/* Keep the baseline arithmetic scalar even under aggressive optimization. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
static inline int64_t tail(const struct batch *b, size_t i, size_t end,
                           int32_t *rq, int32_t *rk)
{
    int64_t dot = 0;
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (; i < end; i += 2) {
        rotate_pair(b->q + i, b->cm + i, rq + i);
        rotate_pair(b->k + i, b->cn + i, rk + i);
        dot += (int64_t)rq[i] * rk[i] + (int64_t)rq[i+1] * rk[i+1];
    }
    return dot;
}

static int scalar(const struct batch *b, int32_t *rq, int32_t *rk, int64_t *scores)
{
    if (!in_range(b))
        return ROPE_RANGE;
    for (size_t row = 0; row < b->count; ++row)
        scores[row] = tail(b, row * b->d, (row + 1) * b->d, rq, rk);
    return ROPE_OK;
}

#ifdef ROPE_X86
/* In each pair multiply (x,y) by (c,c), then add (y,x) times (-s,s).
 * Arithmetic right shift rounds down, so negative numerators need 8191
 * instead of 8192 to break half-unit ties away from zero. */
__attribute__((target("avx2")))
static inline __m256i rotate8(const int32_t *x, const int32_t *cs)
{
    __m256i xy = _mm256_loadu_si256((const __m256i *)x);
    __m256i table = _mm256_loadu_si256((const __m256i *)cs);
    __m256i yx = _mm256_shuffle_epi32(xy, _MM_SHUFFLE(2, 3, 0, 1));
    __m256i c = _mm256_shuffle_epi32(table, _MM_SHUFFLE(2, 2, 0, 0));
    __m256i s = _mm256_shuffle_epi32(table, _MM_SHUFFLE(3, 3, 1, 1));
    s = _mm256_sign_epi32(s, _mm256_setr_epi32(-1, 1, -1, 1, -1, 1, -1, 1));
    __m256i v = _mm256_add_epi32(_mm256_mullo_epi32(xy, c), _mm256_mullo_epi32(yx, s));
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(8192), _mm256_srai_epi32(v, 31));
    return _mm256_srai_epi32(_mm256_add_epi32(v, bias), 14);
}

__attribute__((target("avx2")))
static int avx2(const struct batch *b, int32_t *rq, int32_t *rk, int64_t *scores)
{
    if (!in_range(b))
        return ROPE_RANGE;
    for (size_t row = 0; row < b->count; ++row) {
        size_t i = row * b->d, end = i + b->d;
        __m256i sum = _mm256_setzero_si256();
        for (; i + 8 <= end; i += 8) {
            __m256i u = rotate8(b->q + i, b->cm + i);
            __m256i v = rotate8(b->k + i, b->cn + i);
            _mm256_storeu_si256((__m256i *)(rq + i), u);
            _mm256_storeu_si256((__m256i *)(rk + i), v);
            /* Widen the even and odd products separately before adding. */
            __m256i even = _mm256_mul_epi32(u, v);
            __m256i odd = _mm256_mul_epi32(_mm256_srli_epi64(u, 32), _mm256_srli_epi64(v, 32));
            sum = _mm256_add_epi64(sum, _mm256_add_epi64(even, odd));
        }
        int64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, sum);
        scores[row] = lanes[0] + lanes[1] + lanes[2] + lanes[3] + tail(b, i, end, rq, rk);
    }
    return ROPE_OK;
}

__attribute__((target("avx512f")))
static inline __m512i rotate16(const int32_t *x, const int32_t *cs)
{
    __m512i xy = _mm512_loadu_si512(x);
    __m512i table = _mm512_loadu_si512(cs);
    __m512i yx = _mm512_shuffle_epi32(xy, _MM_SHUFFLE(2, 3, 0, 1));
    __m512i c = _mm512_shuffle_epi32(table, _MM_SHUFFLE(2, 2, 0, 0));
    __m512i s = _mm512_shuffle_epi32(table, _MM_SHUFFLE(3, 3, 1, 1));
    s = _mm512_mask_sub_epi32(s, 0x5555, _mm512_setzero_si512(), s);
    __m512i v = _mm512_add_epi32(_mm512_mullo_epi32(xy, c), _mm512_mullo_epi32(yx, s));
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(8192), _mm512_srai_epi32(v, 31));
    return _mm512_srai_epi32(_mm512_add_epi32(v, bias), 14);
}

__attribute__((target("avx512f")))
static int avx512f(const struct batch *b, int32_t *rq, int32_t *rk, int64_t *scores)
{
    if (!in_range(b))
        return ROPE_RANGE;
    for (size_t row = 0; row < b->count; ++row) {
        size_t i = row * b->d, end = i + b->d;
        __m512i sum = _mm512_setzero_si512();
        for (; i + 16 <= end; i += 16) {
            __m512i u = rotate16(b->q + i, b->cm + i);
            __m512i v = rotate16(b->k + i, b->cn + i);
            _mm512_storeu_si512(rq + i, u);
            _mm512_storeu_si512(rk + i, v);
            __m512i even = _mm512_mul_epi32(u, v);
            __m512i odd = _mm512_mul_epi32(_mm512_srli_epi64(u, 32), _mm512_srli_epi64(v, 32));
            sum = _mm512_add_epi64(sum, _mm512_add_epi64(even, odd));
        }
        scores[row] = _mm512_reduce_add_epi64(sum) + tail(b, i, end, rq, rk);
    }
    return ROPE_OK;
}
#endif

int rope_run(int isa, size_t d, size_t count,
             const int32_t *q, const int32_t *k,
             const int32_t *cm, const int32_t *cn,
             int32_t *rq, int32_t *rk, int64_t *scores)
{
    const struct batch b = {d, count, q, k, cm, cn};
    if (!valid(&b, rq, rk, scores) || isa < ROPE_SCALAR || isa > ROPE_AUTO)
        return ROPE_INVALID;
    if (!rope_supported(isa))
        return ROPE_UNAVAILABLE;
#ifdef ROPE_X86
    if (isa == ROPE_AVX512F || (isa == ROPE_AUTO && rope_supported(ROPE_AVX512F)))
        return avx512f(&b, rq, rk, scores);
    if (isa == ROPE_AVX2 || (isa == ROPE_AUTO && rope_supported(ROPE_AVX2)))
        return avx2(&b, rq, rk, scores);
#endif
    return scalar(&b, rq, rk, scores);
}

/* Independent reference. Compute one matrix row at a time and round using
 * signed division and remainder. Never multiply untrusted output values. */
static int64_t coordinate(const int32_t *x, const int32_t *cs, size_t j)
{
    size_t base = j - j % 2;
    int64_t a = cs[base], b = cs[base + 1];
    int64_t num = (j % 2 ? b : a) * x[base] + (j % 2 ? a : -b) * x[base + 1];
    int64_t rem = num % 16384;
    return num / 16384 + (rem >= 8192) - (rem <= -8192);
}

int rope_verify(size_t d, size_t count,
                const int32_t *q, const int32_t *k,
                const int32_t *cm, const int32_t *cn,
                const int32_t *rq, const int32_t *rk, const int64_t *scores)
{
    const struct batch b = {d, count, q, k, cm, cn};
    if (!valid(&b, rq, rk, scores))
        return ROPE_INVALID;
    if (!in_range(&b))
        return ROPE_RANGE;
    for (size_t row = 0; row < count; ++row) {
        int64_t score = 0;
        for (size_t j = row * d; j < (row + 1) * d; ++j) {
            int64_t u = coordinate(q, cm, j), v = coordinate(k, cn, j);
            if (u != rq[j] || v != rk[j])
                return ROPE_MISMATCH;
            score += u * v;
        }
        if (scores[row] != score)
            return ROPE_MISMATCH;
    }
    return ROPE_OK;
}
