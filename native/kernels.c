#include "kernels.h"

#if (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SIMD 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))
#else
#define SIMD 0
#endif

int valid_center(const int64_t *rewards, size_t groups, size_t g)
{
    if (!rewards || !groups || g < 2 || g > 1024 ||
        groups > SIZE_MAX / sizeof(*rewards) / g)
        return 0;
    for (size_t i = 0; i < groups * g; ++i)
        if (rewards[i] < INT32_MIN || rewards[i] > INT32_MAX)
            return 0;
    return 1;
}

int valid_ppo(const int64_t *ratio, const int64_t *adv, size_t n,
              int64_t unit, int64_t eps)
{
    if (!ratio || !adv || !n || n > SIZE_MAX / sizeof(*ratio) ||
        eps <= 0 || eps >= unit || unit > INT32_MAX - eps)
        return 0;
    for (size_t i = 0; i < n; ++i)
        if (ratio[i] < 1 || ratio[i] > INT32_MAX ||
            adv[i] < INT32_MIN || adv[i] > INT32_MAX)
            return 0;
    return 1;
}

/* Each group sum and each scaled reward have magnitude at most 2^41.
   Even summing the absolute centered outputs stays below 2^53. */
static void center_scalar(const int64_t *rewards, int64_t *out,
                          size_t groups, size_t g)
{
    for (size_t k = 0; k < groups; ++k, rewards += g, out += g) {
        int64_t sum = 0;
        for (size_t i = 0; i < g; ++i)
            sum += rewards[i];
        for (size_t i = 0; i < g; ++i)
            out[i] = (int64_t)g * rewards[i] - sum;
    }
}

static void ppo_scalar(const int64_t *ratio, const int64_t *adv,
                       int64_t *out, int64_t *mask, size_t n,
                       int64_t unit, int64_t eps)
{
    for (size_t i = 0; i < n; ++i) {
        const int64_t r = ratio[i], a = adv[i];
        const int64_t raw = r * a;
        /* A negative advantage reverses the order of the endpoints. */
        const int64_t cap = a * (a < 0 ? unit - eps : unit + eps);
        out[i] = raw < cap ? raw : cap;
        mask[i] = cap < raw;
    }
}

#if SIMD
/* Each qword's low signed dword equals the original input. Widening
   products are exact even at INT32_MIN. A product has magnitude < 2^62. */
static AVX2 __m256i tail4(size_t count)
{
    return _mm256_cmpgt_epi64(_mm256_set1_epi64x((int64_t)count),
                              _mm256_setr_epi64x(0, 1, 2, 3));
}

static AVX2 void center_avx2(const int64_t *rewards, int64_t *out,
                            size_t groups, size_t g)
{
    const size_t end = g - g % 4;
    const __m256i scale = _mm256_set1_epi64x((int64_t)g);
    const __m256i tail = tail4(g - end);
    for (size_t k = 0; k < groups; ++k, rewards += g, out += g) {
        __m256i sum = _mm256_setzero_si256();
        for (size_t i = 0; i < end; i += 4)
            sum = _mm256_add_epi64(sum, _mm256_loadu_si256((const __m256i_u *)(rewards + i)));
        __m256i last = _mm256_setzero_si256();
        if (end < g) {
            last = _mm256_maskload_epi64((const long long *)(rewards + end), tail);
            sum = _mm256_add_epi64(sum, last);
        }
        /* Butterfly reduction leaves the same group sum in every lane. */
        sum = _mm256_add_epi64(sum, _mm256_permute4x64_epi64(sum, 0x4e));
        sum = _mm256_add_epi64(sum, _mm256_shuffle_epi32(sum, 0x4e));
        for (size_t i = 0; i < end; i += 4) {
            const __m256i r = _mm256_loadu_si256((const __m256i_u *)(rewards + i));
            const __m256i y = _mm256_sub_epi64(_mm256_mul_epi32(scale, r), sum);
            _mm256_storeu_si256((__m256i_u *)(out + i), y);
        }
        if (end < g) {
            const __m256i y = _mm256_sub_epi64(_mm256_mul_epi32(scale, last), sum);
            _mm256_maskstore_epi64((long long *)(out + end), tail, y);
        }
    }
}

static AVX512F void center_avx512f(const int64_t *rewards, int64_t *out,
                                  size_t groups, size_t g)
{
    const size_t end = g - g % 8;
    const __m512i scale = _mm512_set1_epi64((int64_t)g);
    const __mmask8 tail = (__mmask8)((1U << (g - end)) - 1U);
    for (size_t k = 0; k < groups; ++k, rewards += g, out += g) {
        __m512i sum = _mm512_setzero_si512();
        for (size_t i = 0; i < end; i += 8)
            sum = _mm512_add_epi64(sum, _mm512_loadu_si512(rewards + i));
        __m512i last = _mm512_setzero_si512();
        if (end < g) {
            last = _mm512_maskz_loadu_epi64(tail, rewards + end);
            sum = _mm512_add_epi64(sum, last);
        }
        sum = _mm512_add_epi64(sum, _mm512_shuffle_i64x2(sum, sum, 0x4e));
        sum = _mm512_add_epi64(sum, _mm512_shuffle_i64x2(sum, sum, 0xb1));
        sum = _mm512_add_epi64(sum, _mm512_shuffle_epi32(sum, 0x4e));
        for (size_t i = 0; i < end; i += 8) {
            const __m512i r = _mm512_loadu_si512(rewards + i);
            const __m512i y = _mm512_sub_epi64(_mm512_mul_epi32(scale, r), sum);
            _mm512_storeu_si512(out + i, y);
        }
        if (end < g) {
            const __m512i y = _mm512_sub_epi64(_mm512_mul_epi32(scale, last), sum);
            _mm512_mask_storeu_epi64(out + end, tail, y);
        }
    }
}

/* Compare the two signed products directly. At a boundary or at zero
   advantage the products tie, so the strict comparison yields a zero bit. */
static AVX2 void ppo_avx2(const int64_t *ratio, const int64_t *adv,
                         int64_t *out, int64_t *mask, size_t n,
                         int64_t unit, int64_t eps)
{
    const __m256i lo = _mm256_set1_epi64x(unit - eps);
    const __m256i hi = _mm256_set1_epi64x(unit + eps);
    const __m256i tail = tail4(n % 4);
    for (size_t i = 0; i < n; i += 4) {
        const int partial = n - i < 4;
        const __m256i r = partial
            ? _mm256_maskload_epi64((const long long *)(ratio + i), tail)
            : _mm256_loadu_si256((const __m256i_u *)(ratio + i));
        const __m256i a = partial
            ? _mm256_maskload_epi64((const long long *)(adv + i), tail)
            : _mm256_loadu_si256((const __m256i_u *)(adv + i));
        const __m256i clamp = _mm256_min_epi32(_mm256_max_epi32(r, lo), hi);
        const __m256i raw = _mm256_mul_epi32(r, a);
        const __m256i clipped = _mm256_mul_epi32(clamp, a);
        const __m256i active = _mm256_cmpgt_epi64(raw, clipped);
        const __m256i y = _mm256_blendv_epi8(raw, clipped, active);
        const __m256i m = _mm256_srli_epi64(active, 63);
        if (partial) {
            _mm256_maskstore_epi64((long long *)(out + i), tail, y);
            _mm256_maskstore_epi64((long long *)(mask + i), tail, m);
        } else {
            _mm256_storeu_si256((__m256i_u *)(out + i), y);
            _mm256_storeu_si256((__m256i_u *)(mask + i), m);
        }
    }
}

static AVX512F void ppo_avx512f(const int64_t *ratio, const int64_t *adv,
                               int64_t *out, int64_t *mask, size_t n,
                               int64_t unit, int64_t eps)
{
    const __m512i lo = _mm512_set1_epi64(unit - eps);
    const __m512i hi = _mm512_set1_epi64(unit + eps);
    const __mmask8 tail = (__mmask8)((1U << (n % 8)) - 1U);
    for (size_t i = 0; i < n; i += 8) {
        const __mmask8 lanes = n - i < 8 ? tail : 0xff;
        const __m512i r = _mm512_maskz_loadu_epi64(lanes, ratio + i);
        const __m512i a = _mm512_maskz_loadu_epi64(lanes, adv + i);
        const __m512i clamp = _mm512_min_epi64(_mm512_max_epi64(r, lo), hi);
        const __m512i raw = _mm512_mul_epi32(r, a);
        const __m512i clipped = _mm512_mul_epi32(clamp, a);
        const __mmask8 active = _mm512_cmpgt_epi64_mask(raw, clipped);
        const __m512i m = _mm512_maskz_set1_epi64(active, 1);
        _mm512_mask_storeu_epi64(out + i, lanes, _mm512_min_epi64(raw, clipped));
        _mm512_mask_storeu_epi64(mask + i, lanes, m);
    }
}
#endif

size_t available_kernels(Kernel result[3])
{
    size_t n = 0;
    result[n++] = (Kernel){"scalar", center_scalar, ppo_scalar};
#if SIMD
    /* Compiler feature checks include OS support for extended register state. */
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        result[n++] = (Kernel){"avx2", center_avx2, ppo_avx2};
    if (__builtin_cpu_supports("avx512f"))
        result[n++] = (Kernel){"avx512f", center_avx512f, ppo_avx512f};
#endif
    return n;
}
