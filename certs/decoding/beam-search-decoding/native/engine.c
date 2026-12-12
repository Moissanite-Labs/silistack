#include "engine.h"

static void mask_scalar(const int64_t *z, const int64_t *keep, int64_t *out, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        out[i] = keep[i] ? z[i] : INT64_MIN;
}

static void penalty_scalar(const int64_t *z, const int64_t *repeated, int64_t theta,
                           int64_t *out, size_t n)
{
    const int64_t square = theta * theta;
    for (size_t i = 0; i < n; ++i) {
        const int64_t scale = repeated[i] ? (z[i] < 0 ? square : 1) : theta;
        out[i] = z[i] * scale;
    }
}

/* Divide once per row. Adding den-1 before division could overflow. */
static int64_t cutoff(int64_t peak, int64_t num, int64_t den)
{
    const int64_t product = peak * num;
    return product / den + (product % den != 0);
}

static void min_p_scalar(const int64_t *mass, int64_t num, int64_t den,
                         int64_t *keep, size_t n)
{
    int64_t peak = 0;
    for (size_t i = 0; i < n; ++i)
        if (mass[i] > peak)
            peak = mass[i];

    const int64_t limit = cutoff(peak, num, den);
    for (size_t i = 0; i < n; ++i)
        keep[i] = mass[i] >= limit;
}

static size_t scan_tail(const int64_t *mass, int64_t threshold, int64_t *prefix,
                        size_t n, size_t start, size_t found)
{
    int64_t running = start ? prefix[start - 1] : 0;
    for (size_t i = start; i < n; ++i) {
        running += mass[i];
        prefix[i] = running;
        if (!found && running >= threshold)
            found = i + 1;
    }
    return found ? found : n + 1;
}

static size_t scan_scalar(const int64_t *mass, int64_t threshold, int64_t *prefix,
                          size_t n)
{
    return scan_tail(mass, threshold, prefix, n, 0, 0);
}

static void expand_scalar(const int64_t *beam, const int64_t *token, int64_t *out,
                          size_t rows, size_t cols)
{
    for (size_t b = 0; b < rows; ++b)
        for (size_t v = 0; v < cols; ++v)
            out[b * cols + v] = beam[b] + token[b * cols + v];
}

/* The output array doubles as a heap with the worst retained item on top.
   Later candidates lose all ties with the root, so a strict score comparison
   alone suffices when screening a block in input order. */
static int worse(const int64_t *s, size_t a, size_t b)
{
    return s[a] < s[b] || (s[a] == s[b] && a > b);
}

static void sift(const int64_t *s, size_t *heap, size_t k, size_t pos)
{
    const size_t item = heap[pos];
    while (pos < k / 2) {
        size_t child = pos * 2 + 1;
        if (child + 1 < k && worse(s, heap[child + 1], heap[child]))
            ++child;
        if (!worse(s, heap[child], item))
            break;
        heap[pos] = heap[child];
        pos = child;
    }
    heap[pos] = item;
}

static void heap_init(const int64_t *s, size_t *heap, size_t k)
{
    for (size_t i = 0; i < k; ++i)
        heap[i] = i;
    for (size_t i = k / 2; i > 0; --i)
        sift(s, heap, k, i - 1);
}

static void offer(const int64_t *s, size_t *heap, size_t k, size_t i)
{
    if (s[i] > s[heap[0]]) {
        heap[0] = i;
        sift(s, heap, k, 0);
    }
}

static void finish_topk(const int64_t *s, size_t *heap, size_t n, size_t k, size_t start)
{
    for (size_t i = start; i < n; ++i)
        offer(s, heap, k, i);
    while (k > 1) {
        const size_t worst = heap[0];
        --k;
        heap[0] = heap[k];
        heap[k] = worst;
        sift(s, heap, k, 0);
    }
}

static void topk_scalar(const int64_t *s, size_t *indices, size_t n, size_t k)
{
    if (!k)
        return;
    heap_init(s, indices, k);
    finish_topk(s, indices, n, k, k);
}

static const struct engine scalar = {
    "scalar", mask_scalar, penalty_scalar, min_p_scalar, scan_scalar, expand_scalar, topk_scalar
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

#define V256 __attribute__((target("avx2")))
#define V512 __attribute__((target("avx512f")))

static V256 __m256i load4(const int64_t *x)
{
    return _mm256_loadu_si256((const __m256i_u *)x);
}

static V256 void store4(int64_t *x, __m256i v)
{
    _mm256_storeu_si256((__m256i_u *)x, v);
}

static V256 void mask256(const int64_t *z, const int64_t *keep, int64_t *out, size_t n)
{
    const __m256i floor = _mm256_set1_epi64x(INT64_MIN);
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        const __m256i flags = _mm256_sub_epi64(_mm256_setzero_si256(), load4(keep + i));
        store4(out + i, _mm256_blendv_epi8(floor, load4(z + i), flags));
    }
    if (i < n)
        mask_scalar(z + i, keep + i, out + i, n - i);
}

static V512 void mask512(const int64_t *z, const int64_t *keep, int64_t *out, size_t n)
{
    const __m512i floor = _mm512_set1_epi64(INT64_MIN);
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        const __mmask8 flags = _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(keep + i),
                                                        _mm512_setzero_si512());
        _mm512_storeu_si512(out + i, _mm512_mask_loadu_epi64(floor, flags, z + i));
    }
    if (i < n)
        mask_scalar(z + i, keep + i, out + i, n - i);
}

/* Both instruction sets provide 32-by-32-bit products. The low 64 bits
   are a0*b0 + 2^32*(a1*b0 + a0*b1), even for signed inputs. */
static V256 __m256i multiply4(__m256i a, __m256i b)
{
    const __m256i cross = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b),
                                           _mm256_mul_epu32(a, _mm256_srli_epi64(b, 32)));
    return _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_slli_epi64(cross, 32));
}

static V512 __m512i multiply8(__m512i a, __m512i b)
{
    const __m512i cross = _mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(a, 32), b),
                                           _mm512_mul_epu32(a, _mm512_srli_epi64(b, 32)));
    return _mm512_add_epi64(_mm512_mul_epu32(a, b), _mm512_slli_epi64(cross, 32));
}

static V256 void penalty256(const int64_t *z, const int64_t *repeated, int64_t theta,
                            int64_t *out, size_t n)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i factor = _mm256_set1_epi64x(theta);
    const __m256i square = _mm256_set1_epi64x(theta * theta);
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        const __m256i x = load4(z + i);
        const __m256i neg = _mm256_cmpgt_epi64(zero, x);
        const __m256i flags = _mm256_sub_epi64(zero, load4(repeated + i));
        if (theta == 2) {
            const __m256i adjusted = _mm256_blendv_epi8(x, _mm256_slli_epi64(x, 2), neg);
            store4(out + i, _mm256_blendv_epi8(_mm256_slli_epi64(x, 1), adjusted, flags));
        } else {
            const __m256i adjusted = _mm256_blendv_epi8(one, square, neg);
            store4(out + i, multiply4(x, _mm256_blendv_epi8(factor, adjusted, flags)));
        }
    }
    if (i < n)
        penalty_scalar(z + i, repeated + i, theta, out + i, n - i);
}

static V512 void penalty512(const int64_t *z, const int64_t *repeated, int64_t theta,
                            int64_t *out, size_t n)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i factor = _mm512_set1_epi64(theta);
    const __m512i square = _mm512_set1_epi64(theta * theta);
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        const __m512i x = _mm512_loadu_si512(z + i);
        const __mmask8 neg = _mm512_cmplt_epi64_mask(x, zero);
        const __mmask8 flags = _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(repeated + i), zero);
        if (theta == 2) {
            const __m512i adjusted = _mm512_mask_slli_epi64(x, neg, x, 2);
            _mm512_storeu_si512(out + i, _mm512_mask_slli_epi64(adjusted, (__mmask8)~flags, x, 1));
        } else {
            const __m512i adjusted = _mm512_mask_blend_epi64(neg, one, square);
            _mm512_storeu_si512(out + i, multiply8(x, _mm512_mask_blend_epi64(flags, factor, adjusted)));
        }
    }
    if (i < n)
        penalty_scalar(z + i, repeated + i, theta, out + i, n - i);
}

static V256 void min_p256(const int64_t *mass, int64_t num, int64_t den,
                          int64_t *keep, size_t n)
{
    const __m256i zero = _mm256_setzero_si256();
    __m256i maxima = zero;
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        const __m256i x = load4(mass + i);
        maxima = _mm256_blendv_epi8(maxima, x, _mm256_cmpgt_epi64(x, maxima));
    }
    int64_t lanes[4], peak = 0;
    store4(lanes, maxima);
    for (size_t j = 0; j < 4; ++j)
        if (lanes[j] > peak)
            peak = lanes[j];
    for (; i < n; ++i)
        if (mass[i] > peak)
            peak = mass[i];

    const int64_t limit = cutoff(peak, num, den);
    const __m256i below = _mm256_set1_epi64x(limit - 1);
    for (i = 0; n - i >= 4; i += 4) {
        const __m256i flags = _mm256_cmpgt_epi64(load4(mass + i), below);
        store4(keep + i, _mm256_sub_epi64(zero, flags));
    }
    for (; i < n; ++i)
        keep[i] = mass[i] >= limit;
}

static V512 void min_p512(const int64_t *mass, int64_t num, int64_t den,
                          int64_t *keep, size_t n)
{
    __m512i maxima = _mm512_setzero_si512();
    size_t i = 0;
    for (; n - i >= 8; i += 8)
        maxima = _mm512_max_epi64(maxima, _mm512_loadu_si512(mass + i));
    int64_t peak = _mm512_reduce_max_epi64(maxima);
    for (; i < n; ++i)
        if (mass[i] > peak)
            peak = mass[i];

    const int64_t limit = cutoff(peak, num, den);
    const __m512i bound = _mm512_set1_epi64(limit);
    for (i = 0; n - i >= 8; i += 8) {
        const __mmask8 flags = _mm512_cmpge_epi64_mask(_mm512_loadu_si512(mass + i), bound);
        _mm512_storeu_si512(keep + i, _mm512_maskz_set1_epi64(flags, 1));
    }
    for (; i < n; ++i)
        keep[i] = mass[i] >= limit;
}

/* Parallel inclusive scan within each block. Carry the last lane into
   every lane of the next block. Keep writing after the first crossing. */
static V256 size_t scan256(const int64_t *mass, int64_t threshold, int64_t *prefix, size_t n)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i below = _mm256_set1_epi64x(threshold - 1);
    __m256i carry = zero;
    size_t i = 0, found = 0;
    for (; n - i >= 4; i += 4) {
        __m256i x = load4(mass + i);
        const __m256i shift = _mm256_permute4x64_epi64(x, _MM_SHUFFLE(2, 1, 0, 0));
        x = _mm256_add_epi64(x, _mm256_blend_epi32(shift, zero, 3));
        x = _mm256_add_epi64(x, _mm256_permute2x128_si256(x, x, 0x08));
        x = _mm256_add_epi64(x, carry);
        store4(prefix + i, x);
        carry = _mm256_permute4x64_epi64(x, 0xff);
        const __m256i hit = _mm256_cmpgt_epi64(x, below);
        const unsigned bits = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(hit));
        if (!found && bits)
            found = i + (size_t)__builtin_ctz(bits) + 1;
    }
    return scan_tail(mass, threshold, prefix, n, i, found);
}

static V512 size_t scan512(const int64_t *mass, int64_t threshold, int64_t *prefix, size_t n)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i bound = _mm512_set1_epi64(threshold);
    __m512i carry = zero;
    size_t i = 0, found = 0;
    for (; n - i >= 8; i += 8) {
        __m512i x = _mm512_loadu_si512(mass + i);
        x = _mm512_add_epi64(x, _mm512_alignr_epi64(x, zero, 7));
        x = _mm512_add_epi64(x, _mm512_alignr_epi64(x, zero, 6));
        x = _mm512_add_epi64(x, _mm512_alignr_epi64(x, zero, 4));
        x = _mm512_add_epi64(x, carry);
        _mm512_storeu_si512(prefix + i, x);
        carry = _mm512_permutexvar_epi64(_mm512_set1_epi64(7), x);
        const unsigned bits = _mm512_cmpge_epi64_mask(x, bound);
        if (!found && bits)
            found = i + (size_t)__builtin_ctz(bits) + 1;
    }
    return scan_tail(mass, threshold, prefix, n, i, found);
}

static V256 void expand256(const int64_t *beam, const int64_t *token, int64_t *out,
                           size_t rows, size_t cols)
{
    for (size_t b = 0; b < rows; ++b) {
        const __m256i base = _mm256_set1_epi64x(beam[b]);
        const size_t offset = b * cols;
        size_t v = 0;
        for (; cols - v >= 4; v += 4)
            store4(out + offset + v, _mm256_add_epi64(base, load4(token + offset + v)));
        for (; v < cols; ++v)
            out[offset + v] = beam[b] + token[offset + v];
    }
}

static V512 void expand512(const int64_t *beam, const int64_t *token, int64_t *out,
                           size_t rows, size_t cols)
{
    for (size_t b = 0; b < rows; ++b) {
        const __m512i base = _mm512_set1_epi64(beam[b]);
        const size_t offset = b * cols;
        size_t v = 0;
        for (; cols - v >= 8; v += 8) {
            const __m512i x = _mm512_loadu_si512(token + offset + v);
            _mm512_storeu_si512(out + offset + v, _mm512_add_epi64(base, x));
        }
        for (; v < cols; ++v)
            out[offset + v] = beam[b] + token[offset + v];
    }
}

/* Visit surviving lanes in ascending index order. Recheck against the
   live heap root, since an earlier lane may have raised the cutoff. */
static void offer_lanes(const int64_t *s, size_t *heap, size_t k, size_t i, unsigned bits)
{
    while (bits) {
        offer(s, heap, k, i + (size_t)__builtin_ctz(bits));
        bits &= bits - 1;
    }
}

static V256 void topk256(const int64_t *s, size_t *indices, size_t n, size_t k)
{
    if (!k)
        return;
    heap_init(s, indices, k);
    size_t i = k;
    for (; n - i >= 4; i += 4) {
        const __m256i limit = _mm256_set1_epi64x(s[indices[0]]);
        const __m256i mask = _mm256_cmpgt_epi64(load4(s + i), limit);
        const unsigned bits = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(mask));
        offer_lanes(s, indices, k, i, bits);
    }
    finish_topk(s, indices, n, k, i);
}

static V512 void topk512(const int64_t *s, size_t *indices, size_t n, size_t k)
{
    if (!k)
        return;
    heap_init(s, indices, k);
    size_t i = k;
    for (; n - i >= 8; i += 8) {
        const __m512i limit = _mm512_set1_epi64(s[indices[0]]);
        const unsigned bits = _mm512_cmpgt_epi64_mask(_mm512_loadu_si512(s + i), limit);
        offer_lanes(s, indices, k, i, bits);
    }
    finish_topk(s, indices, n, k, i);
}

static const struct engine v256 = {
    "avx2", mask256, penalty256, min_p256, scan256, expand256, topk256
};
static const struct engine v512 = {
    "avx512f", mask512, penalty512, min_p512, scan512, expand512, topk512
};
#endif

const struct engine *get_engine(enum backend which)
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    /* Runtime feature checks include OS support for extended register state. */
    if ((which == AUTO || which == AVX512F) && __builtin_cpu_supports("avx512f"))
        return &v512;
    if ((which == AUTO || which == AVX2) && __builtin_cpu_supports("avx2"))
        return &v256;
#endif
    return which == SCALAR || which == AUTO ? &scalar : NULL;
}
