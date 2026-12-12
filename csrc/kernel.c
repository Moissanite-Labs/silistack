#include "kernel.h"

#include <stddef.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ST_SIMD 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))
#else
#define ST_SIMD 0
#endif

/* Keep the reference loops scalar even in optimized benchmark builds. */
#if defined(__GNUC__) && !defined(__clang__)
#define SCALAR __attribute__((optimize("no-tree-vectorize")))
#else
#define SCALAR
#endif

static int resolve(int isa)
{
#if ST_SIMD
    if ((isa == ST_AUTO || isa == ST_AVX512F) && __builtin_cpu_supports("avx512f"))
        return ST_AVX512F;
    if ((isa == ST_AUTO || isa == ST_AVX2) && __builtin_cpu_supports("avx2"))
        return ST_AVX2;
#endif
    return (isa == ST_AUTO || isa == ST_SCALAR) ? ST_SCALAR : ST_UNSUPPORTED;
}

int st_available(int isa)
{
    return resolve(isa) != ST_UNSUPPORTED;
}

/* Avoid evaluating even a transient rows * cols * element_size overflow. */
static int fits(uint64_t rows, size_t cols, size_t element_size)
{
    return rows && cols && cols <= SIZE_MAX / element_size / rows;
}

/* Each sum is bounded by UINT32_MAX entries times UINT32_MAX per entry. */
struct totals {
    uint64_t target;
    uint64_t draft;
    uint64_t kept;
};

typedef struct totals mass_fn(size_t, const uint32_t *, const uint32_t *,
                             uint32_t *, uint32_t *);

static SCALAR struct totals mass_scalar(size_t n, const uint32_t *p, const uint32_t *q,
                                       uint32_t *overlap, uint32_t *residual)
{
    struct totals sum = {0, 0, 0};
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (size_t i = 0; i < n; ++i) {
        uint32_t a = p[i], b = q[i];
        uint32_t k = a < b ? a : b;
        overlap[i] = k;
        residual[i] = a - k;
        sum.target += a;
        sum.draft += b;
        sum.kept += k;
    }
    return sum;
}

#if ST_SIMD
/* Widen before addition. Each 64-bit lane sums a pair of 32-bit lanes. */
static AVX2 inline __m256i pairs256(__m256i x)
{
    const __m256i low = _mm256_set1_epi64x(UINT32_MAX);
    return _mm256_add_epi64(_mm256_and_si256(x, low), _mm256_srli_epi64(x, 32));
}

static AVX2 inline uint64_t sum256(__m256i x)
{
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, x);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

static AVX2 struct totals mass256(size_t n, const uint32_t *p, const uint32_t *q,
                                  uint32_t *overlap, uint32_t *residual)
{
    __m256i a_sum = _mm256_setzero_si256();
    __m256i b_sum = _mm256_setzero_si256();
    __m256i k_sum = _mm256_setzero_si256();
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(p + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i k = _mm256_min_epu32(a, b);
        _mm256_storeu_si256((__m256i *)(overlap + i), k);
        _mm256_storeu_si256((__m256i *)(residual + i), _mm256_sub_epi32(a, k));
        a_sum = _mm256_add_epi64(a_sum, pairs256(a));
        b_sum = _mm256_add_epi64(b_sum, pairs256(b));
        k_sum = _mm256_add_epi64(k_sum, pairs256(k));
    }
    struct totals sum = mass_scalar(n - i, p + i, q + i, overlap + i, residual + i);
    sum.target += sum256(a_sum);
    sum.draft += sum256(b_sum);
    sum.kept += sum256(k_sum);
    return sum;
}

static AVX512F inline __m512i pairs512(__m512i x)
{
    const __m512i low = _mm512_set1_epi64(UINT32_MAX);
    return _mm512_add_epi64(_mm512_and_si512(x, low), _mm512_srli_epi64(x, 32));
}

static AVX512F inline uint64_t sum512(__m512i x)
{
    uint64_t lanes[8];
    _mm512_storeu_si512(lanes, x);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3] +
           lanes[4] + lanes[5] + lanes[6] + lanes[7];
}

static AVX512F struct totals mass512(size_t n, const uint32_t *p, const uint32_t *q,
                                     uint32_t *overlap, uint32_t *residual)
{
    __m512i a_sum = _mm512_setzero_si512();
    __m512i b_sum = _mm512_setzero_si512();
    __m512i k_sum = _mm512_setzero_si512();
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        __m512i a = _mm512_loadu_si512(p + i);
        __m512i b = _mm512_loadu_si512(q + i);
        __m512i k = _mm512_min_epu32(a, b);
        _mm512_storeu_si512(overlap + i, k);
        _mm512_storeu_si512(residual + i, _mm512_sub_epi32(a, k));
        a_sum = _mm512_add_epi64(a_sum, pairs512(a));
        b_sum = _mm512_add_epi64(b_sum, pairs512(b));
        k_sum = _mm512_add_epi64(k_sum, pairs512(k));
    }
    struct totals sum = mass_scalar(n - i, p + i, q + i, overlap + i, residual + i);
    sum.target += sum512(a_sum);
    sum.draft += sum512(b_sum);
    sum.kept += sum512(k_sum);
    return sum;
}
#endif

int st_mass(int isa, uint32_t batch, uint32_t vocab,
            const uint32_t *p, const uint32_t *q,
            uint32_t *overlap, uint32_t *residual,
            uint64_t *accepted, uint64_t *rejected)
{
    int mode = resolve(isa);
    if (mode == ST_UNSUPPORTED)
        return ST_UNSUPPORTED;
    if (!p || !q || !overlap || !residual || !accepted || !rejected ||
        !fits(batch, vocab, sizeof(*p)) || !fits(batch, 1, sizeof(*accepted)))
        return ST_INVALID;
    mass_fn *run = mass_scalar;
#if ST_SIMD
    if (mode == ST_AVX2)
        run = mass256;
    if (mode == ST_AVX512F)
        run = mass512;
#endif
    for (size_t b = 0; b < batch; ++b) {
        size_t start = b * vocab;
        struct totals s = run(vocab, p + start, q + start,
                              overlap + start, residual + start);
        if (!s.target || s.target != s.draft)
            return ST_INVALID;
        accepted[b] = s.kept;
        rejected[b] = s.target - s.kept;
    }
    return ST_OK;
}

static SCALAR int accept_scalar(size_t n, const uint32_t *q, const uint32_t *k,
                                const uint32_t *offset, uint32_t *kept)
{
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (size_t i = 0; i < n; ++i) {
        if (k[i] > q[i] || offset[i] >= q[i])
            return ST_INVALID;
        kept[i] = offset[i] < k[i];
    }
    return ST_OK;
}

#if ST_SIMD
/* Flip the sign bit to order unsigned lanes with a signed comparison. */
static AVX2 inline __m256i ordered256(const uint32_t *values)
{
    __m256i x = _mm256_loadu_si256((const __m256i *)values);
    return _mm256_xor_si256(x, _mm256_set1_epi32(INT32_MIN));
}

static AVX2 int accept256(size_t n, const uint32_t *q, const uint32_t *k,
                          const uint32_t *offset, uint32_t *kept)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m256i mass = ordered256(q + i);
        __m256i limit = ordered256(k + i);
        __m256i draw = ordered256(offset + i);
        __m256i valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(limit, mass),
                                            _mm256_cmpgt_epi32(mass, draw));
        if (_mm256_movemask_epi8(valid) != -1)
            return ST_INVALID;
        __m256i flags = _mm256_srli_epi32(_mm256_cmpgt_epi32(limit, draw), 31);
        _mm256_storeu_si256((__m256i *)(kept + i), flags);
    }
    return accept_scalar(n - i, q + i, k + i, offset + i, kept + i);
}

static AVX512F int accept512(size_t n, const uint32_t *q, const uint32_t *k,
                             const uint32_t *offset, uint32_t *kept)
{
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        __m512i mass = _mm512_loadu_si512(q + i);
        __m512i limit = _mm512_loadu_si512(k + i);
        __m512i draw = _mm512_loadu_si512(offset + i);
        __mmask16 valid = _mm512_cmp_epu32_mask(limit, mass, _MM_CMPINT_LE) &
                          _mm512_cmp_epu32_mask(draw, mass, _MM_CMPINT_LT);
        if (valid != UINT16_MAX)
            return ST_INVALID;
        __mmask16 flags = _mm512_cmp_epu32_mask(draw, limit, _MM_CMPINT_LT);
        _mm512_storeu_si512(kept + i, _mm512_maskz_set1_epi32(flags, 1));
    }
    return accept_scalar(n - i, q + i, k + i, offset + i, kept + i);
}
#endif

int st_accept(int isa, uint32_t count, const uint32_t *q,
              const uint32_t *overlap, const uint32_t *offset, uint32_t *kept)
{
    int mode = resolve(isa);
    if (mode == ST_UNSUPPORTED)
        return ST_UNSUPPORTED;
    if (!q || !overlap || !offset || !kept || !fits(1, count, sizeof(*q)))
        return ST_INVALID;
#if ST_SIMD
    if (mode == ST_AVX2)
        return accept256(count, q, overlap, offset, kept);
    if (mode == ST_AVX512F)
        return accept512(count, q, overlap, offset, kept);
#endif
    return accept_scalar(count, q, overlap, offset, kept);
}

int st_draw(uint32_t vocab, const uint32_t *q, const uint32_t *overlap,
            const uint32_t *residual, uint64_t ticket, uint64_t fallback,
            uint32_t *token, uint32_t *accepted)
{
    if (!q || !overlap || !residual || !token || !accepted ||
        !fits(1, vocab, sizeof(*q)))
        return ST_INVALID;

    uint64_t scale = 0, lost = 0, gain = 0;
    uint32_t draft = 0, replacement = 0, keep = 0;
    for (uint32_t i = 0; i < vocab; ++i) {
        uint32_t k = overlap[i], r = residual[i];
        /* Check k=min(k+r,q), representability of p=k+r, and later sum p=sum q. */
        if (k > q[i] || (r && k != q[i]) || r > UINT32_MAX - k)
            return ST_INVALID;
        if (ticket >= scale && ticket - scale < q[i]) {
            draft = i;
            keep = ticket - scale < k;
        }
        if (fallback >= gain && fallback - gain < r)
            replacement = i;
        scale += q[i];
        lost += q[i] - k;
        gain += r;
    }
    if (gain != lost || ticket >= scale || (gain ? fallback >= gain : fallback != 0))
        return ST_INVALID;
    *token = keep ? draft : replacement;
    *accepted = keep;
    return ST_OK;
}

typedef int mask_fn(const uint64_t *, const uint64_t *, size_t, size_t);

/* In topological order the parent has already passed. Exactly one new bit
 * must be set, even in the final partially occupied word. */
static SCALAR int mask_tail(const uint64_t *row, const uint64_t *parent,
                            size_t node, size_t start, size_t words)
{
    uint64_t bit = UINT64_C(1) << (node % 64);
    uint64_t bad = 0;
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (size_t j = start; j < words; ++j) {
        uint64_t expected = j == node / 64 ? bit : 0;
        bad |= row[j] ^ parent[j] ^ expected;
    }
    return bad == 0;
}

static int mask_scalar(const uint64_t *row, const uint64_t *parent, size_t node,
                       size_t words)
{
    return mask_tail(row, parent, node, 0, words);
}

#if ST_SIMD
/* Variable shifts by 64 or more yield zero. The shift in lane j is
 * node - 64*j, interpreted unsigned, so only the self bit survives. */
static AVX2 int mask256(const uint64_t *row, const uint64_t *parent, size_t node,
                        size_t words)
{
    __m256i offsets = _mm256_sub_epi64(_mm256_set1_epi64x((int64_t)node),
                                       _mm256_setr_epi64x(0, 64, 128, 192));
    __m256i bad = _mm256_setzero_si256();
    size_t j = 0;
    for (; words - j >= 4; j += 4) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(row + j));
        __m256i b = _mm256_loadu_si256((const __m256i *)(parent + j));
        __m256i self = _mm256_sllv_epi64(_mm256_set1_epi64x(1), offsets);
        bad = _mm256_or_si256(bad, _mm256_xor_si256(_mm256_xor_si256(a, b), self));
        offsets = _mm256_sub_epi64(offsets, _mm256_set1_epi64x(256));
    }
    return _mm256_testz_si256(bad, bad) && mask_tail(row, parent, node, j, words);
}

static AVX512F int mask512(const uint64_t *row, const uint64_t *parent, size_t node,
                           size_t words)
{
    const __m512i indices = _mm512_setr_epi64(0, 64, 128, 192, 256, 320, 384, 448);
    __m512i offsets = _mm512_sub_epi64(_mm512_set1_epi64((int64_t)node), indices);
    __m512i bad = _mm512_setzero_si512();
    size_t j = 0;
    for (; words - j >= 8; j += 8) {
        __m512i a = _mm512_loadu_si512(row + j);
        __m512i b = _mm512_loadu_si512(parent + j);
        __m512i self = _mm512_sllv_epi64(_mm512_set1_epi64(1), offsets);
        bad = _mm512_or_si512(bad, _mm512_xor_si512(_mm512_xor_si512(a, b), self));
        offsets = _mm512_sub_epi64(offsets, _mm512_set1_epi64(512));
    }
    return !_mm512_test_epi64_mask(bad, bad) && mask_tail(row, parent, node, j, words);
}
#endif

int st_masks(int isa, uint32_t batch, uint32_t nodes,
             const int32_t *parents, const uint64_t *masks)
{
    int mode = resolve(isa);
    if (mode == ST_UNSUPPORTED)
        return ST_UNSUPPORTED;
    size_t words = ((size_t)nodes + 63) / 64;
    if (!parents || !masks || nodes > INT32_MAX ||
        !fits((uint64_t)batch * nodes, words, sizeof(*masks)))
        return ST_INVALID;
    mask_fn *check = mask_scalar;
#if ST_SIMD
    if (mode == ST_AVX2)
        check = mask256;
    if (mode == ST_AVX512F)
        check = mask512;
#endif
    for (size_t b = 0; b < batch; ++b) {
        const int32_t *tree = parents + b * nodes;
        const uint64_t *root = masks + b * nodes * words;
        if (tree[0] != -1 || root[0] != 1)
            return ST_INVALID;
        for (size_t j = 1; j < words; ++j)
            if (root[j])
                return ST_INVALID;
        for (size_t i = 1; i < nodes; ++i) {
            int32_t parent = tree[i];
            if (parent < 0 || (size_t)parent >= i)
                return ST_INVALID;
            if (!check(root + i * words, root + (size_t)parent * words, i, words))
                return ST_INVALID;
        }
    }
    return ST_OK;
}
