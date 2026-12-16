#include "merge.h"

#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SM_X86 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#else
#define SM_X86 0
#endif

/*
 * For any subtree, ell <= 2^12 * 2^24 and |o[k]| <= ell * 2^20.
 * Every active score is at least (final_max - 24), so the subtree sums are
 * multiples of 2^(final_max - subtree_max). All right shifts are exact.
 * Adding a divisible bias makes negative lanes portable in C11 and lets
 * AVX2 use logical shifts without a signed 64-bit shift instruction.
 */
#define BIAS (INT64_C(1) << 57)

struct ops {
    int (*valid_values)(const int32_t *, size_t);
    void (*add)(int64_t *, const int32_t *, size_t, unsigned);
    void (*merge)(int64_t *, const int64_t *, const int64_t *, size_t, unsigned);
};

static int valid(const struct sm_row *r, const struct ops *ops)
{
    if (!r || !r->scores || !r->active || !r->values ||
        r->n == 0 || r->n > SM_MAX_ROWS || r->d == 0 || r->d > SM_MAX_DIM)
        return 0;
    int32_t lo = SM_SCORE_LIMIT, hi = -SM_SCORE_LIMIT;
    for (size_t j = 0; j < r->n; ++j) {
        int32_t s = r->scores[j];
        if (r->active[j] > 1 || s < -SM_SCORE_LIMIT || s > SM_SCORE_LIMIT)
            return 0;
        if (r->active[j]) {
            if (s < lo) lo = s;
            if (s > hi) hi = s;
        }
    }
    return hi - lo <= SM_BITS && ops->valid_values(r->values, r->n * r->d);
}

static int valid_scalar(const int32_t *v, size_t n)
{
    for (size_t k = 0; k < n; ++k)
        if (v[k] < -SM_VALUE_LIMIT || v[k] > SM_VALUE_LIMIT) return 0;
    return 1;
}

static void add_scalar(int64_t *dst, const int32_t *v, size_t d, unsigned bits)
{
    int64_t weight = INT64_C(1) << bits;
    for (size_t k = 0; k < d; ++k)
        dst[k] += weight * v[k];
}

static void merge_scalar(int64_t *dst, const int64_t *hi, const int64_t *lo,
                         size_t d, unsigned bits)
{
    for (size_t k = 0; k < d; ++k)
        dst[k] = hi[k] + ((lo[k] + BIAS) >> bits) - (BIAS >> bits);
}

#if SM_X86
static AVX2 int valid_256(const int32_t *v, size_t n)
{
    __m256i lo = _mm256_set1_epi32(-SM_VALUE_LIMIT);
    __m256i hi = _mm256_set1_epi32(SM_VALUE_LIMIT);
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(v + k));
        __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi32(lo, x), _mm256_cmpgt_epi32(x, hi));
        if (_mm256_movemask_epi8(bad)) return 0;
    }
    return valid_scalar(v + k, n - k);
}

static AVX2 void add_256(int64_t *dst, const int32_t *v, size_t d, unsigned bits)
{
    __m128i count = _mm_cvtsi32_si128((int)bits);
    size_t k = 0;
    for (; k + 4 <= d; k += 4) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(v + k));
        __m256i x = _mm256_sll_epi64(_mm256_cvtepi32_epi64(raw), count);
        __m256i y = _mm256_loadu_si256((const __m256i *)(dst + k));
        _mm256_storeu_si256((__m256i *)(dst + k), _mm256_add_epi64(x, y));
    }
    add_scalar(dst + k, v + k, d - k, bits);
}

static AVX2 void merge_256(int64_t *dst, const int64_t *hi, const int64_t *lo,
                           size_t d, unsigned bits)
{
    __m128i count = _mm_cvtsi32_si128((int)bits);
    __m256i bias = _mm256_set1_epi64x(BIAS);
    __m256i correction = _mm256_srl_epi64(bias, count);
    size_t k = 0;
    for (; k + 4 <= d; k += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(lo + k));
        __m256i y = _mm256_loadu_si256((const __m256i *)(hi + k));
        x = _mm256_srl_epi64(_mm256_add_epi64(x, bias), count);
        y = _mm256_sub_epi64(y, correction);
        _mm256_storeu_si256((__m256i *)(dst + k), _mm256_add_epi64(x, y));
    }
    merge_scalar(dst + k, hi + k, lo + k, d - k, bits);
}

static AVX512 int valid_512(const int32_t *v, size_t n)
{
    __m512i lo = _mm512_set1_epi32(-SM_VALUE_LIMIT);
    __m512i hi = _mm512_set1_epi32(SM_VALUE_LIMIT);
    size_t k = 0;
    for (; k + 16 <= n; k += 16) {
        __m512i x = _mm512_loadu_si512(v + k);
        if (_mm512_cmpgt_epi32_mask(lo, x) | _mm512_cmpgt_epi32_mask(x, hi))
            return 0;
    }
    return valid_scalar(v + k, n - k);
}

static AVX512 void add_512(int64_t *dst, const int32_t *v, size_t d, unsigned bits)
{
    __m128i count = _mm_cvtsi32_si128((int)bits);
    size_t k = 0;
    for (; k + 8 <= d; k += 8) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(v + k));
        __m512i x = _mm512_sll_epi64(_mm512_cvtepi32_epi64(raw), count);
        __m512i y = _mm512_loadu_si512(dst + k);
        _mm512_storeu_si512(dst + k, _mm512_add_epi64(x, y));
    }
    add_scalar(dst + k, v + k, d - k, bits);
}

static AVX512 void merge_512(int64_t *dst, const int64_t *hi, const int64_t *lo,
                             size_t d, unsigned bits)
{
    __m128i count = _mm_cvtsi32_si128((int)bits);
    size_t k = 0;
    for (; k + 8 <= d; k += 8) {
        __m512i x = _mm512_sra_epi64(_mm512_loadu_si512(lo + k), count);
        __m512i y = _mm512_loadu_si512(hi + k);
        _mm512_storeu_si512(dst + k, _mm512_add_epi64(x, y));
    }
    merge_scalar(dst + k, hi + k, lo + k, d - k, bits);
}
#endif

static const struct ops *resolve(enum sm_isa isa)
{
    static const struct ops scalar = { valid_scalar, add_scalar, merge_scalar };
#if SM_X86
    static const struct ops avx2 = { valid_256, add_256, merge_256 };
    static const struct ops avx512 = { valid_512, add_512, merge_512 };
    if ((isa == SM_AUTO || isa == SM_AVX512F) && __builtin_cpu_supports("avx512f"))
        return &avx512;
    if ((isa == SM_AUTO || isa == SM_AVX2) && __builtin_cpu_supports("avx2"))
        return &avx2;
#endif
    return (isa == SM_SCALAR || isa == SM_AUTO) ? &scalar : NULL;
}

int sm_supported(enum sm_isa isa)
{
    return resolve(isa) != NULL;
}

static void init(struct sm_summary *s, size_t d)
{
    s->m = SM_EMPTY;
    s->ell = 0;
    memset(s->o, 0, d * sizeof(*s->o));
}

static void make_tile(struct sm_summary *s, const struct sm_row *r,
                      size_t start, size_t stop, const struct ops *ops)
{
    init(s, r->d);
    for (size_t j = start; j < stop; ++j)
        if (r->active[j] && r->scores[j] > s->m)
            s->m = r->scores[j];
    for (size_t j = start; j < stop; ++j) {
        if (!r->active[j]) continue;
        unsigned bits = (unsigned)(SM_BITS + r->scores[j] - s->m);
        s->ell += INT64_C(1) << bits;
        ops->add(s->o, r->values + j * r->d, r->d, bits);
    }
}

static void copy(struct sm_summary *dst, const struct sm_summary *src, size_t d)
{
    dst->m = src->m;
    dst->ell = src->ell;
    memcpy(dst->o, src->o, d * sizeof(*src->o));
}

static void combine(struct sm_summary *a, const struct sm_summary *b,
                    size_t d, const struct ops *ops)
{
    if (!b->ell) return;
    if (!a->ell) {
        copy(a, b, d);
        return;
    }
    const struct sm_summary *hi = a->m >= b->m ? a : b;
    const struct sm_summary *lo = hi == a ? b : a;
    unsigned bits = (unsigned)(hi->m - lo->m);
    ops->merge(a->o, hi->o, lo->o, d, bits);
    a->ell = hi->ell + (lo->ell >> bits);
    a->m = hi->m;
}

int sm_reduce(const struct sm_row *row, size_t tile, enum sm_tree tree,
              enum sm_isa isa, struct sm_summary *out)
{
    static const size_t widths[] = { 1, 2, 3, 5, 8, 16 };
    const struct ops *ops = resolve(isa);
    if (!out || !ops || (tree != SM_LINEAR && tree != SM_SPLIT) || !valid(row, ops))
        return 0;
    /* Level k is occupied iff bit k of the number of tiles is set.
       It represents 2^k adjacent tiles. At most 4096 leaves fit. */
    struct sm_summary pending[13], current;
    init(out, row->d);
    size_t count = 0;
    for (size_t i = 0; i < row->n; ++count) {
        size_t width = tile ? tile : widths[count % (sizeof widths / sizeof *widths)];
        size_t end = width < row->n - i ? i + width : row->n;
        make_tile(&current, row, i, end, ops);
        i = end;
        if (tree == SM_LINEAR) {
            combine(out, &current, row->d, ops);
        } else {
            size_t k = 0;
            while (count & ((size_t)1 << k)) {
                combine(&current, &pending[k], row->d, ops);
                ++k;
            }
            copy(&pending[k], &current, row->d);
        }
    }
    if (tree == SM_SPLIT)
        for (size_t k = 0; count; ++k, count >>= 1)
            if (count & 1) combine(out, &pending[k], row->d, ops);
    return 1;
}
