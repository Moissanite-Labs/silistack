#include "dot.h"

#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(MX_SCALAR_ONLY)
#define MX_SIMD 1
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))
#else
#define MX_SIMD 0
#endif

/* Even the largest E4M3 sum is at most 32 * (448 * 512)^2 < 2^41.
 * Thus INT64_MIN is unambiguous as a private invalid-block sentinel. */
static const int8_t twice[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static int64_t scalar4(const uint8_t *a, const uint8_t *b, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n / 2; ++i) {
        sum += twice[a[i] & 15] * twice[b[i] & 15];
        sum += twice[a[i] >> 4] * twice[b[i] >> 4];
    }
    if (n & 1)
        sum += twice[a[n / 2] & 15] * twice[b[n / 2] & 15];
    return sum;
}

/* E4M3 in units of the smallest subnormal, 2^-9. */
static int32_t units8(uint8_t code)
{
    unsigned e = (code >> 3) & 15;
    int32_t m = code & 7;
    if (e)
        m = (8 + m) << (e - 1);
    return code & 128 ? -m : m;
}

static int64_t scalar8(const uint8_t *a, const uint8_t *b, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((a[i] & 127) == 127 || (b[i] & 127) == 127)
            return INT64_MIN;
        sum += (int64_t)units8(a[i]) * units8(b[i]);
    }
    return sum;
}

#if MX_SIMD
static AVX2 __m256i unpack4(const uint8_t *p)
{
    __m128i bytes = _mm_loadu_si128((const void *)p);
    __m256i pairs = _mm256_cvtepu8_epi16(bytes);
    __m256i split = _mm256_or_si256(pairs, _mm256_slli_epi16(pairs, 4));
    __m256i indices = _mm256_and_si256(split, _mm256_set1_epi8(15));
    __m128i lut = _mm_loadu_si128((const void *)twice);
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut), indices);
}

static AVX2 int64_t avx2_4(const uint8_t *a, const uint8_t *b)
{
    __m256i x = unpack4(a), y = unpack4(b);
    /* Move both signs to y for the unsigned-by-signed byte multiply.
     * Each pair has magnitude <= 288, so the instruction never saturates. */
    __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x),
                                          _mm256_sign_epi8(y, x));
    __m256i four = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(four),
                              _mm256_extracti128_si256(four, 1));
    r = _mm_add_epi32(r, _mm_srli_si128(r, 8));
    r = _mm_add_epi32(r, _mm_srli_si128(r, 4));
    return _mm_cvtsi128_si32(r);
}

static AVX512F int64_t avx512_4(const uint8_t *a, const uint8_t *b)
{
    /* Use 32-bit lanes throughout so the path needs no byte extension ISA. */
    const __m512i lut = _mm512_cvtepi8_epi32(_mm_loadu_si128((const void *)twice));
    __m512i x = _mm512_cvtepu8_epi32(_mm_loadu_si128((const void *)a));
    __m512i y = _mm512_cvtepu8_epi32(_mm_loadu_si128((const void *)b));
    /* Permutation indices automatically select the low four bits. */
    __m512i lo = _mm512_mullo_epi32(_mm512_permutexvar_epi32(x, lut),
                                    _mm512_permutexvar_epi32(y, lut));
    __m512i hi = _mm512_mullo_epi32(
        _mm512_permutexvar_epi32(_mm512_srli_epi32(x, 4), lut),
        _mm512_permutexvar_epi32(_mm512_srli_epi32(y, 4), lut));
    return _mm512_reduce_add_epi32(_mm512_add_epi32(lo, hi));
}

/* For unsigned magnitude code c, e = c >> 3. The normal formula
 * (8 + fraction) << (e - 1) is >= c for every e >= 1. For e = 0,
 * the vector shift count wraps to 0xffffffff and yields zero by ISA
 * definition, so max selects the subnormal significand c itself. */
static AVX2 __m256i mag256(__m256i c)
{
    __m256i shift = _mm256_sub_epi32(_mm256_srli_epi32(c, 3),
                                     _mm256_set1_epi32(1));
    __m256i m = _mm256_or_si256(_mm256_and_si256(c, _mm256_set1_epi32(7)),
                                _mm256_set1_epi32(8));
    return _mm256_max_epi32(c, _mm256_sllv_epi32(m, shift));
}

static AVX2 int64_t avx2_8(const uint8_t *a, const uint8_t *b)
{
    const __m256i mask = _mm256_set1_epi32(127);
    /* Reject either NaN code before widening the lanes. */
    __m256i raw_a = _mm256_loadu_si256((const void *)a);
    __m256i raw_b = _mm256_loadu_si256((const void *)b);
    __m256i max_byte = _mm256_set1_epi8(127);
    __m256i peak = _mm256_max_epu8(_mm256_and_si256(raw_a, max_byte),
                                   _mm256_and_si256(raw_b, max_byte));
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(peak, max_byte)))
        return INT64_MIN;
    __m256i sums = _mm256_setzero_si256();
    for (int i = 0; i < 32; i += 8) {
        __m256i x = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const void *)(a + i)));
        __m256i y = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const void *)(b + i)));
        /* PSIGN zeros the result on zero control. Force the low bit on. */
        __m256i signs = _mm256_or_si256(_mm256_xor_si256(x, y), _mm256_set1_epi32(1));
        x = _mm256_and_si256(x, mask);
        y = _mm256_and_si256(y, mask);
        x = _mm256_sign_epi32(mag256(x), signs);
        y = mag256(y);
        __m256i even = _mm256_mul_epi32(x, y);
        __m256i odd = _mm256_mul_epi32(_mm256_srli_epi64(x, 32),
                                       _mm256_srli_epi64(y, 32));
        sums = _mm256_add_epi64(sums, _mm256_add_epi64(even, odd));
    }
    __m128i r = _mm_add_epi64(_mm256_castsi256_si128(sums),
                              _mm256_extracti128_si256(sums, 1));
    r = _mm_add_epi64(r, _mm_srli_si128(r, 8));
    int64_t result;
    memcpy(&result, &r, sizeof result);
    return result;
}

static AVX512F __m512i mag512(__m512i c)
{
    __m512i shift = _mm512_sub_epi32(_mm512_srli_epi32(c, 3),
                                     _mm512_set1_epi32(1));
    __m512i m = _mm512_or_si512(_mm512_and_si512(c, _mm512_set1_epi32(7)),
                                _mm512_set1_epi32(8));
    return _mm512_max_epi32(c, _mm512_sllv_epi32(m, shift));
}

static AVX512F int64_t avx512_8(const uint8_t *a, const uint8_t *b)
{
    const __m512i mask = _mm512_set1_epi32(127);
    const __m512i zero = _mm512_setzero_si512();
    __m512i sums = zero, peak = zero;
    for (int i = 0; i < 32; i += 16) {
        __m512i x = _mm512_cvtepi8_epi32(_mm_loadu_si128((const void *)(a + i)));
        __m512i y = _mm512_cvtepi8_epi32(_mm_loadu_si128((const void *)(b + i)));
        __mmask16 neg = _mm512_cmplt_epi32_mask(_mm512_xor_si512(x, y), zero);
        x = _mm512_and_si512(x, mask);
        y = _mm512_and_si512(y, mask);
        peak = _mm512_max_epi32(peak, _mm512_max_epi32(x, y));
        x = mag512(x);
        x = _mm512_mask_sub_epi32(x, neg, zero, x);
        y = mag512(y);
        __m512i even = _mm512_mul_epi32(x, y);
        __m512i odd = _mm512_mul_epi32(_mm512_srli_epi64(x, 32),
                                       _mm512_srli_epi64(y, 32));
        sums = _mm512_add_epi64(sums, _mm512_add_epi64(even, odd));
    }
    if (_mm512_cmpeq_epi32_mask(peak, mask))
        return INT64_MIN;
    return _mm512_reduce_add_epi64(sums);
}
#endif

int mx_supported(int isa)
{
#if MX_SIMD
    if (isa == MX_AVX2)
        return !!__builtin_cpu_supports("avx2");
    if (isa == MX_AVX512F)
        return !!__builtin_cpu_supports("avx512f");
#endif
    return isa == MX_SCALAR || isa == MX_AUTO;
}

int mx_dot(int format, int isa, size_t n,
           const uint8_t *a, const uint8_t *sa,
           const uint8_t *b, const uint8_t *sb,
           int64_t *mant, int16_t *exp)
{
    if ((format != MX_E2M1 && format != MX_E4M3) ||
        isa < MX_SCALAR || isa > MX_AUTO)
        return MX_INVALID;
    if (!mx_supported(isa))
        return MX_UNAVAILABLE;
    if (!n)
        return MX_OK;
    if (!a || !b || !sa || !sb || !mant || !exp)
        return MX_INVALID;

    const int packed = format == MX_E2M1;
    int64_t (*kernel)(const uint8_t *, const uint8_t *) = NULL;
#if MX_SIMD
    if (isa == MX_AUTO)
        isa = mx_supported(MX_AVX512F) ? MX_AVX512F :
              mx_supported(MX_AVX2) ? MX_AVX2 : MX_SCALAR;
    if (isa == MX_AVX2)
        kernel = packed ? avx2_4 : avx2_8;
    if (isa == MX_AVX512F)
        kernel = packed ? avx512_4 : avx512_8;
#endif
    for (size_t k = 0; n; ++k) {
        if (sa[k] == 255 || sb[k] == 255)
            return MX_INVALID;
        const size_t count = n < 32 ? n : 32;
        int64_t sum;
        if (kernel && count == 32)
            sum = kernel(a, b);
        else
            sum = packed ? scalar4(a, b, count) : scalar8(a, b, count);
        if (sum == INT64_MIN)
            return MX_INVALID;
        mant[k] = sum;
        exp[k] = (int16_t)(sa[k] + sb[k] - 254 - (packed ? 2 : 18));
        n -= count;
        a += packed ? (count + 1) / 2 : count;
        b += packed ? (count + 1) / 2 : count;
    }
    return MX_OK;
}

/* Add or subtract one limb, propagating the carry or borrow. Working
 * modulo 2^640 implements two's complement even when crossing zero. */
static void accumulate(uint64_t sum[MX_SUM_LIMBS], unsigned k,
                       uint64_t term, int negative)
{
    while (term && k < MX_SUM_LIMBS) {
        uint64_t prev = sum[k];
        if (negative) {
            sum[k] = prev - term;
            term = prev < term;
        } else {
            sum[k] = prev + term;
            term = sum[k] < prev;
        }
        ++k;
    }
}

int mx_reduce(size_t blocks, const int64_t *mant, const int16_t *exp,
              uint64_t out[MX_SUM_LIMBS])
{
    if (!out || (blocks && (!mant || !exp)) || blocks > SIZE_MAX / sizeof *mant)
        return MX_INVALID;
#if SIZE_MAX > UINT64_MAX
    if (blocks > UINT64_MAX)
        return MX_INVALID;
#endif
    /* With < 2^64 terms and at most 524 bits of alignment shift,
     * every partial sum is strictly below 2^(64 + 41 + 524) in magnitude. */
    uint64_t sum[MX_SUM_LIMBS] = {0};
    const int64_t limit = INT64_C(1) << 41;
    for (size_t i = 0; i < blocks; ++i) {
        int64_t m = mant[i];
        if (m <= -limit || m >= limit || exp[i] < MX_SUM_EXP || exp[i] > 252)
            return MX_INVALID;
        uint64_t magnitude = (uint64_t)(m < 0 ? -m : m);
        unsigned shift = (unsigned)(exp[i] - MX_SUM_EXP);
        unsigned k = shift / 64, bits = shift % 64;
        accumulate(sum, k, magnitude << bits, m < 0);
        if (bits)
            accumulate(sum, k + 1, magnitude >> (64 - bits), m < 0);
    }
    memcpy(out, sum, sizeof sum);
    return MX_OK;
}
