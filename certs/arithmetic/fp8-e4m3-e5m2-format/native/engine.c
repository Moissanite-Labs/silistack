#include "engine.h"
#include <limits.h>

static unsigned fraction_bits(fp8_format fmt)
{
    return fmt == E4M3FN ? 3 : 2;
}

static unsigned last_code(fp8_format fmt)
{
    return fmt == E4M3FN ? 126 : 123;
}

/* Minimum subnormal units cancel the exponent bias. For exponent field e
   the shift of the integer significand is max(e - 1, 0). */
static int64_t decode_one(fp8_format fmt, uint8_t code)
{
    unsigned m = code & 127;
    if (m > last_code(fmt)) {
        if (fmt == E5M2 && m == 124)
            return code < 128 ? FP8_POS_INF : FP8_NEG_INF;
        return FP8_NAN;
    }
    unsigned f = fraction_bits(fmt);
    unsigned e = m >> f;
    int64_t unit = INT64_C(1) << f;
    int64_t x = e ? (unit + (m & (unit - 1))) << (e - 1) : m;
    return code < 128 ? x : -x;
}

static void decode_scalar(fp8_format fmt, const uint8_t *codes,
                          int64_t *out, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        out[i] = decode_one(fmt, codes[i]);
}

/* x / 2^extra is in minimum subnormal units. The retained low bit breaks
   ties. Adding a rounded significand to (shift << f) also handles a carry
   into the next exponent and crossing the last finite code. */
static uint8_t round_one(fp8_format fmt, int64_t x, uint8_t hint,
                         bool saturate, unsigned extra)
{
    uint64_t mag = x < 0 ? 0 - (uint64_t)x : (uint64_t)x;
    unsigned f = fraction_bits(fmt);
    uint64_t high = mag >> (f + extra);
#if defined(__GNUC__) || defined(__clang__)
    /* floor(log2(max(1, high))) without a zero argument to clz. */
    unsigned shift = (unsigned)(sizeof(unsigned long long) * CHAR_BIT) - 1u
                     - (unsigned)__builtin_clzll(high | 1);
#else
    unsigned shift = 0;
    while (high > 1) {
        high >>= 1;
        ++shift;
    }
#endif
    unsigned drop = shift + extra;
    uint64_t q = mag >> drop;
    uint64_t half = UINT64_C(1) << (drop - 1);
    uint64_t rem = mag - (q << drop);
    if (rem > half || (rem == half && (q & 1)))
        ++q;
    unsigned code = (shift << f) + (unsigned)q;
    unsigned cap = last_code(fmt) + !saturate;
    unsigned sign = x < 0 || (x == 0 && (hint & 128)) ? 128 : 0;
    return (uint8_t)(sign | (code < cap ? code : cap));
}

static void encode_scalar(fp8_format fmt, const int64_t *twice,
                          const uint8_t *hint, bool saturate,
                          uint8_t *out, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        out[i] = round_one(fmt, twice[i], hint ? hint[i] : 0, saturate, 1);
}

/* At most FP8_DOT_LIMIT terms, each bounded by (448 * 512)^2. Every
   partial sum, including any SIMD reduction order, fits signed 64 bits. */
static bool finish_dot(const uint8_t *a, const uint8_t *b, size_t n,
                       int64_t *out, int64_t sum)
{
    for (size_t i = 0; i < n; ++i) {
        int64_t x = decode_one(E4M3FN, a[i]);
        int64_t y = decode_one(E4M3FN, b[i]);
        if (x == FP8_NAN || y == FP8_NAN)
            return false;
        sum += x * y;
    }
    *out = sum;
    return true;
}

static bool dot_scalar(const uint8_t *a, const uint8_t *b, size_t n,
                       int64_t *out)
{
    return n <= FP8_DOT_LIMIT && finish_dot(a, b, n, out, 0);
}

uint8_t fp8_sequential(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint8_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t x = decode_one(E4M3FN, a[i]);
        int64_t y = decode_one(E4M3FN, b[i]);
        if (x == FP8_NAN || y == FP8_NAN)
            return 0x7f;
        int64_t z = decode_one(E4M3FN, acc) * 512 + x * y;
        /* Exact cancellation gives +0, except for -0 plus -0. */
        uint8_t hint = acc == 0x80 ? (a[i] ^ b[i]) : 0;
        acc = round_one(E4M3FN, z, hint, true, 9);
    }
    return acc;
}

#if (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(FP8_SCALAR_ONLY)
#define HAVE_SIMD 1
#include <immintrin.h>
#include <string.h>

#define TARGET_AVX2 __attribute__((target("avx2")))
#define TARGET_AVX512 __attribute__((target("avx512f")))

/* Four packed bytes to signed 64-bit lanes, with no over-read. */
TARGET_AVX2
static __m256i read4(const uint8_t *codes)
{
    int32_t word;
    memcpy(&word, codes, sizeof word);
    return _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(word));
}

TARGET_AVX2
static void decode_avx2(fp8_format fmt, const uint8_t *codes, int64_t *out,
                        size_t n)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i f = _mm256_set1_epi64x(fraction_bits(fmt));
    const __m256i unit = _mm256_sllv_epi64(one, f);
    while (n >= 4) {
        __m256i raw = read4(codes);
        __m256i sign = _mm256_cmpgt_epi64(zero, raw);
        __m256i m = _mm256_and_si256(raw, _mm256_set1_epi64x(127));
        __m256i e = _mm256_srlv_epi64(m, f);
        __m256i normal = _mm256_cmpgt_epi64(e, zero);
        __m256i significand = _mm256_or_si256(_mm256_and_si256(unit, normal),
            _mm256_and_si256(m, _mm256_sub_epi64(unit, one)));
        __m256i mag = _mm256_sllv_epi64(significand, _mm256_add_epi64(e, normal));
        if (fmt == E5M2) {
            __m256i inf = _mm256_cmpeq_epi64(m, _mm256_set1_epi64x(124));
            mag = _mm256_blendv_epi8(mag, _mm256_set1_epi64x(FP8_POS_INF), inf);
        }
        __m256i val = _mm256_sub_epi64(_mm256_xor_si256(mag, sign), sign);
        __m256i nan = _mm256_cmpgt_epi64(m, _mm256_set1_epi64x(fmt == E4M3FN ? 126 : 124));
        val = _mm256_blendv_epi8(val, _mm256_set1_epi64x(FP8_NAN), nan);
        _mm256_storeu_si256((__m256i *)out, val);
        codes += 4;
        out += 4;
        n -= 4;
    }
    decode_scalar(fmt, codes, out, n);
}

/* Clip magnitudes above both overflow boundaries. Binary search for the
   high bit gives the grid shift in five steps even on lanes with zero.
   Dropping k low bits after adding 2^(k-1) - 1 + retained_lsb implements
   ties to even, including carries across a power of two. */
TARGET_AVX2
static void encode_avx2(fp8_format fmt, const int64_t *twice,
                        const uint8_t *hint, bool saturate,
                        uint8_t *out, size_t n)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i f = _mm256_set1_epi64x(fraction_bits(fmt));
    const __m256i cap = _mm256_set1_epi64x(last_code(fmt) + !saturate);
    const __m256i limit = _mm256_set1_epi64x(INT64_C(1) << 33);
    while (n >= 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)twice);
        __m256i neg = _mm256_cmpgt_epi64(zero, x);
        __m256i mag = _mm256_sub_epi64(_mm256_xor_si256(x, neg), neg);
        /* INT64_MIN has unsigned magnitude 2^63. */
        __m256i huge = _mm256_or_si256(_mm256_cmpgt_epi64(mag, limit),
                                      _mm256_cmpgt_epi64(zero, mag));
        mag = _mm256_blendv_epi8(mag, limit, huge);
        if (hint) {
            neg = _mm256_blendv_epi8(neg, read4(hint), _mm256_cmpeq_epi64(x, zero));
            hint += 4;
        }
        __m256i sign = _mm256_and_si256(neg, _mm256_set1_epi64x(128));
        __m256i high = _mm256_srlv_epi64(mag, _mm256_add_epi64(f, one));
        __m256i shift = zero;
        for (int step = 16; step; step >>= 1) {
            __m256i take = _mm256_cmpgt_epi64(high, _mm256_set1_epi64x((1 << step) - 1));
            __m256i inc = _mm256_and_si256(take, _mm256_set1_epi64x(step));
            shift = _mm256_or_si256(shift, inc);
            high = _mm256_srlv_epi64(high, inc);
        }
        __m256i drop = _mm256_add_epi64(shift, one);
        __m256i odd = _mm256_and_si256(_mm256_srlv_epi64(mag, drop), one);
        __m256i bias = _mm256_add_epi64(_mm256_sllv_epi64(one, shift),
                                       _mm256_sub_epi64(odd, one));
        __m256i q = _mm256_srlv_epi64(_mm256_add_epi64(mag, bias), drop);
        __m256i code = _mm256_add_epi64(_mm256_sllv_epi64(shift, f), q);
        code = _mm256_blendv_epi8(code, cap, _mm256_cmpgt_epi64(code, cap));
        code = _mm256_or_si256(code, sign);
        /* Collect low bytes from the two 128-bit halves. */
        __m256i bytes = _mm256_shuffle_epi8(code, _mm256_set1_epi16(0x0800));
        __m128i packed = _mm_unpacklo_epi16(_mm256_castsi256_si128(bytes),
                                           _mm256_extracti128_si256(bytes, 1));
        int32_t word = _mm_cvtsi128_si32(packed);
        memcpy(out, &word, sizeof word);
        twice += 4;
        out += 4;
        n -= 4;
    }
    encode_scalar(fmt, twice, hint, saturate, out, n);
}

/* E4M3FN fits in signed 32-bit lanes before multiplication. */
TARGET_AVX2
static __m256i e4_lanes8(__m256i raw, __m256i m)
{
    __m256i e = _mm256_srli_epi32(m, 3);
    __m256i normal = _mm256_cmpgt_epi32(e, _mm256_setzero_si256());
    __m256i sig = _mm256_or_si256(_mm256_and_si256(m, _mm256_set1_epi32(7)),
                                  _mm256_and_si256(normal, _mm256_set1_epi32(8)));
    __m256i mag = _mm256_sllv_epi32(sig, _mm256_add_epi32(e, normal));
    return _mm256_sign_epi32(mag, raw);
}

TARGET_AVX2
static bool dot_avx2(const uint8_t *a, const uint8_t *b, size_t n, int64_t *out)
{
    if (n > FP8_DOT_LIMIT)
        return false;
    __m256i sums = _mm256_setzero_si256();
    const __m256i mask = _mm256_set1_epi32(127);
    while (n >= 8) {
        __m256i x = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)a));
        __m256i y = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)b));
        __m256i mx = _mm256_and_si256(x, mask);
        __m256i my = _mm256_and_si256(y, mask);
        __m256i invalid = _mm256_cmpeq_epi32(_mm256_max_epi32(mx, my), mask);
        if (_mm256_movemask_epi8(invalid))
            return false;
        x = e4_lanes8(x, mx);
        y = e4_lanes8(y, my);
        __m256i even = _mm256_mul_epi32(x, y);
        __m256i odd = _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(y, 32));
        sums = _mm256_add_epi64(sums, _mm256_add_epi64(even, odd));
        a += 8;
        b += 8;
        n -= 8;
    }
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, sums);
    return finish_dot(a, b, n, out, lanes[0] + lanes[1] + lanes[2] + lanes[3]);
}

TARGET_AVX512
static __m512i read8(const uint8_t *codes)
{
    return _mm512_cvtepi8_epi64(_mm_loadl_epi64((const __m128i *)codes));
}

TARGET_AVX512
static void decode_avx512(fp8_format fmt, const uint8_t *codes, int64_t *out,
                          size_t n)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i f = _mm512_set1_epi64(fraction_bits(fmt));
    const __m512i unit = _mm512_sllv_epi64(one, f);
    while (n >= 8) {
        __m512i raw = read8(codes);
        __m512i m = _mm512_and_si512(raw, _mm512_set1_epi64(127));
        __m512i e = _mm512_srlv_epi64(m, f);
        __mmask8 normal = _mm512_cmpgt_epi64_mask(e, zero);
        __m512i sig = _mm512_and_si512(m, _mm512_sub_epi64(unit, one));
        sig = _mm512_mask_add_epi64(sig, normal, sig, unit);
        __m512i mag = _mm512_sllv_epi64(sig, _mm512_mask_sub_epi64(e, normal, e, one));
        if (fmt == E5M2) {
            __mmask8 inf = _mm512_cmpeq_epi64_mask(m, _mm512_set1_epi64(124));
            mag = _mm512_mask_mov_epi64(mag, inf, _mm512_set1_epi64(FP8_POS_INF));
        }
        __mmask8 neg = _mm512_cmpgt_epi64_mask(zero, raw);
        __m512i val = _mm512_mask_sub_epi64(mag, neg, zero, mag);
        __mmask8 nan = _mm512_cmpgt_epi64_mask(m, _mm512_set1_epi64(fmt == E4M3FN ? 126 : 124));
        val = _mm512_mask_mov_epi64(val, nan, _mm512_set1_epi64(FP8_NAN));
        _mm512_storeu_si512(out, val);
        codes += 8;
        out += 8;
        n -= 8;
    }
    decode_scalar(fmt, codes, out, n);
}

TARGET_AVX512
static void encode_avx512(fp8_format fmt, const int64_t *twice,
                          const uint8_t *hint, bool saturate,
                          uint8_t *out, size_t n)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i f = _mm512_set1_epi64(fraction_bits(fmt));
    const __m512i cap = _mm512_set1_epi64(last_code(fmt) + !saturate);
    const __m512i limit = _mm512_set1_epi64(INT64_C(1) << 33);
    while (n >= 8) {
        __m512i x = _mm512_loadu_si512(twice);
        __m512i mag = _mm512_min_epu64(_mm512_abs_epi64(x), limit);
        __m512i sign = _mm512_srai_epi64(x, 63);
        if (hint) {
            sign = _mm512_mask_mov_epi64(sign, _mm512_cmpeq_epi64_mask(x, zero), read8(hint));
            hint += 8;
        }
        sign = _mm512_and_si512(sign, _mm512_set1_epi64(128));
        __m512i high = _mm512_srlv_epi64(mag, _mm512_add_epi64(f, one));
        __m512i shift = zero;
        for (int step = 16; step; step >>= 1) {
            __mmask8 take = _mm512_cmpgt_epi64_mask(high, _mm512_set1_epi64((1 << step) - 1));
            __m512i inc = _mm512_set1_epi64(step);
            shift = _mm512_mask_add_epi64(shift, take, shift, inc);
            high = _mm512_mask_srlv_epi64(high, take, high, inc);
        }
        __m512i drop = _mm512_add_epi64(shift, one);
        __m512i odd = _mm512_and_si512(_mm512_srlv_epi64(mag, drop), one);
        __m512i bias = _mm512_add_epi64(_mm512_sllv_epi64(one, shift),
                                       _mm512_sub_epi64(odd, one));
        __m512i q = _mm512_srlv_epi64(_mm512_add_epi64(mag, bias), drop);
        __m512i code = _mm512_add_epi64(_mm512_sllv_epi64(shift, f), q);
        code = _mm512_or_si512(sign, _mm512_min_epu64(code, cap));
        _mm_storel_epi64((__m128i *)out, _mm512_cvtepi64_epi8(code));
        twice += 8;
        out += 8;
        n -= 8;
    }
    encode_scalar(fmt, twice, hint, saturate, out, n);
}

TARGET_AVX512
static __m512i e4_lanes16(__m512i raw, __m512i m)
{
    __m512i e = _mm512_srli_epi32(m, 3);
    __m512i zero = _mm512_setzero_si512();
    __mmask16 normal = _mm512_cmpgt_epi32_mask(e, zero);
    __m512i sig = _mm512_and_si512(m, _mm512_set1_epi32(7));
    sig = _mm512_mask_add_epi32(sig, normal, sig, _mm512_set1_epi32(8));
    __m512i shift = _mm512_mask_sub_epi32(e, normal, e, _mm512_set1_epi32(1));
    __m512i mag = _mm512_sllv_epi32(sig, shift);
    return _mm512_mask_sub_epi32(mag, _mm512_cmpgt_epi32_mask(zero, raw), zero, mag);
}

TARGET_AVX512
static bool dot_avx512(const uint8_t *a, const uint8_t *b, size_t n, int64_t *out)
{
    if (n > FP8_DOT_LIMIT)
        return false;
    __m512i sums = _mm512_setzero_si512();
    const __m512i mask = _mm512_set1_epi32(127);
    while (n >= 16) {
        __m512i x = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)a));
        __m512i y = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)b));
        __m512i mx = _mm512_and_si512(x, mask);
        __m512i my = _mm512_and_si512(y, mask);
        if (_mm512_cmpeq_epi32_mask(_mm512_max_epi32(mx, my), mask))
            return false;
        x = e4_lanes16(x, mx);
        y = e4_lanes16(y, my);
        __m512i even = _mm512_mul_epi32(x, y);
        __m512i odd = _mm512_mul_epi32(_mm512_srli_epi64(x, 32), _mm512_srli_epi64(y, 32));
        sums = _mm512_add_epi64(sums, _mm512_add_epi64(even, odd));
        a += 16;
        b += 16;
        n -= 16;
    }
    return finish_dot(a, b, n, out, _mm512_reduce_add_epi64(sums));
}
#endif

const fp8_engine *fp8_get(fp8_backend backend)
{
    static const fp8_engine scalar = {
        "scalar", decode_scalar, encode_scalar, dot_scalar
    };
    if (backend == SCALAR)
        return &scalar;
#ifdef HAVE_SIMD
    static const fp8_engine avx2 = {
        "avx2", decode_avx2, encode_avx2, dot_avx2
    };
    static const fp8_engine avx512 = {
        "avx512f", decode_avx512, encode_avx512, dot_avx512
    };
    if (backend == AVX512F && __builtin_cpu_supports("avx512f"))
        return &avx512;
    if (backend == AVX2 && __builtin_cpu_supports("avx2"))
        return &avx2;
#endif
    return NULL;
}

const fp8_engine *fp8_best(void)
{
    const fp8_engine *engine = fp8_get(AVX512F);
    if (!engine)
        engine = fp8_get(AVX2);
    return engine ? engine : fp8_get(SCALAR);
}
