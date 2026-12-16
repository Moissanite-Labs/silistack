/* Integer-only format conversions. Floating point is used only for timings. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define X86_VECTORS 1
#endif

enum { N = 1024 };
_Static_assert(N >= 16 && N % 16 == 0 && 4096 % N == 0,
               "whole vectors must tile the smallest half-ULP interval");
typedef uint32_t Block[N];
typedef void (*Kernel)(const uint32_t *in, Block out[]);
enum { BF16, TF_TRUNC, TF_NEAR, NARROW_FIELDS };
enum { DECODE, ENCODE, HALF_FIELDS };

/* Reference by quotient, remainder and distance to both neighbours.
   A narrowed NaN keeps its sign and high payload and becomes quiet. */
static uint32_t nearest(uint32_t u, uint32_t step)
{
    uint32_t q = u / step, r = u % step;
    if ((u & 0x7fffffff) > 0x7f800000)
        return q | (0x400000 / step);
    return q + (r > step - r || (r == step - r && q % 2));
}

static void reference32(uint32_t u, Block out[], size_t i)
{
    out[BF16][i] = nearest(u, 65536);
    out[TF_NEAR][i] = nearest(u, 8192) * 8192;
    out[TF_TRUNC][i] = u - u % 8192;
    if ((u & 0x7fffffff) > 0x7f800000)
        out[TF_TRUNC][i] |= 0x400000;
}

/* A subnormal magnitude m means m * 2^-24. Its leading bit at
   position p therefore produces a binary32 exponent of p + 103. */
static uint32_t reference16(uint32_t h)
{
    uint32_t sign = (h >> 15) << 31;
    uint32_t m = h % 32768;
    if (!m)
        return sign;
    if (m < 1024) {
        unsigned p = 0;
        while ((2u << p) <= m)
            ++p;
        return sign | ((p + 103) << 23) | ((m - (1u << p)) << (23 - p));
    }
    if (m >= 31744)
        return sign | 0x7f800000 | ((m - 31744) << 13);
    return sign | (0x38000000 + (m << 13));
}

static void narrow_scalar(const uint32_t *in, Block out[])
{
    for (size_t i = 0; i < N; ++i) {
        uint32_t x = in[i], t = x & ~8191u;
        if ((x & 0x7fffffff) > 0x7f800000) {
            out[BF16][i] = (x >> 16) | 64;
            out[TF_NEAR][i] = t | 0x400000;
            out[TF_TRUNC][i] = t | 0x400000;
        } else {
            out[BF16][i] = (x + 0x7fff + ((x >> 16) & 1)) >> 16;
            out[TF_NEAR][i] = (x + 4095 + ((x >> 13) & 1)) & ~8191u;
            out[TF_TRUNC][i] = t;
        }
    }
}

static uint32_t widen(uint32_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 31, m = h & 1023;
    if (!e) {
        if (!m)
            return sign;
        e = 113;
        while (m < 1024) {
            m <<= 1;
            --e;
        }
        m -= 1024;
    } else {
        e = e == 31 ? 255 : e + 112;
    }
    return sign | (e << 23) | (m << 13);
}

/* Inverse on the binary16 image only. Preserve even signalling payloads. */
static uint32_t inverse(uint32_t x)
{
    uint32_t sign = (x >> 16) & 0x8000;
    uint32_t e = (x >> 23) & 255;
    if (!e)
        return sign;
    if (e < 113)
        return sign | (((x & 0x7fffff) | 0x800000) >> (126 - e));
    return sign | ((e == 255 ? 31 : e - 112) << 10) | ((x >> 13) & 1023);
}

static void half_scalar(const uint32_t *in, Block out[])
{
    for (size_t i = 0; i < N; ++i) {
        out[DECODE][i] = widen(in[i]);
        out[ENCODE][i] = inverse(out[DECODE][i]);
    }
}

#ifdef X86_VECTORS
#define V8(x) _mm256_set1_epi32(x)
#define V16(x) _mm512_set1_epi32(x)

__attribute__((target("avx2")))
static void narrow256(const uint32_t *in, Block out[])
{
    for (size_t i = 0; i < N; i += 8) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(in + i));
        __m256i mag = _mm256_and_si256(x, V8(0x7fffffff));
        __m256i nan = _mm256_cmpgt_epi32(mag, V8(0x7f800000));
        __m256i b = _mm256_and_si256(_mm256_srli_epi32(x, 16), V8(1));
        __m256i t = _mm256_and_si256(_mm256_srli_epi32(x, 13), V8(1));
        b = _mm256_add_epi32(x, _mm256_add_epi32(b, V8(32767)));
        t = _mm256_add_epi32(x, _mm256_add_epi32(t, V8(4095)));
        x = _mm256_or_si256(x, _mm256_and_si256(nan, V8(0x400000)));
        b = _mm256_blendv_epi8(b, x, nan);
        t = _mm256_blendv_epi8(t, x, nan);
        _mm256_storeu_si256((__m256i *)(out[BF16] + i), _mm256_srli_epi32(b, 16));
        _mm256_storeu_si256((__m256i *)(out[TF_TRUNC] + i), _mm256_and_si256(x, V8(-8192)));
        _mm256_storeu_si256((__m256i *)(out[TF_NEAR] + i), _mm256_and_si256(t, V8(-8192)));
    }
}

__attribute__((target("avx512f")))
static void narrow512(const uint32_t *in, Block out[])
{
    for (size_t i = 0; i < N; i += 16) {
        __m512i x = _mm512_loadu_si512(in + i);
        __m512i mag = _mm512_and_si512(x, V16(0x7fffffff));
        __mmask16 nan = _mm512_cmpgt_epi32_mask(mag, V16(0x7f800000));
        __m512i b = _mm512_and_si512(_mm512_srli_epi32(x, 16), V16(1));
        __m512i t = _mm512_and_si512(_mm512_srli_epi32(x, 13), V16(1));
        b = _mm512_add_epi32(x, _mm512_add_epi32(b, V16(32767)));
        t = _mm512_add_epi32(x, _mm512_add_epi32(t, V16(4095)));
        x = _mm512_mask_or_epi32(x, nan, x, V16(0x400000));
        b = _mm512_mask_mov_epi32(b, nan, x);
        t = _mm512_mask_mov_epi32(t, nan, x);
        _mm512_storeu_si512(out[BF16] + i, _mm512_srli_epi32(b, 16));
        _mm512_storeu_si512(out[TF_TRUNC] + i, _mm512_and_si512(x, V16(-8192)));
        _mm512_storeu_si512(out[TF_NEAR] + i, _mm512_and_si512(t, V16(-8192)));
    }
}

/* Add the exponent bias difference once for normals and twice for
   specials. For subnormals shift until the leading bit contributes
   one unit to the exponent. Variable shifts of >=32 encode zero. */
__attribute__((target("avx2")))
static void half256(const uint32_t *in, Block out[])
{
    for (size_t i = 0; i < N; i += 8) {
        __m256i h = _mm256_loadu_si256((const __m256i *)(in + i));
        __m256i sign = _mm256_and_si256(h, V8(0x8000));
        __m256i mag = _mm256_and_si256(h, V8(0x7fff));
        __m256i special = _mm256_cmpgt_epi32(mag, V8(0x7bff));
        __m256i f = _mm256_slli_epi32(mag, 13);
        __m256i bias = _mm256_add_epi32(V8(112 << 23),
                                        _mm256_and_si256(special, V8(112 << 23)));
        __m256i small = _mm256_cmpgt_epi32(V8(1024), mag);
        if (_mm256_movemask_epi8(small)) {
            for (unsigned j = 0; j < 10; ++j) {
                __m256i need = _mm256_cmpgt_epi32(V8(1 << 23), f);
                f = _mm256_add_epi32(f, _mm256_and_si256(need, f));
                bias = _mm256_sub_epi32(bias, _mm256_and_si256(need, V8(1 << 23)));
            }
            bias = _mm256_andnot_si256(_mm256_cmpeq_epi32(mag, V8(0)), bias);
        }
        __m256i x = _mm256_add_epi32(bias, f);
        __m256i raw = _mm256_or_si256(x, _mm256_slli_epi32(sign, 16));
        _mm256_storeu_si256((__m256i *)(out[DECODE] + i), raw);

        __m256i e = _mm256_srli_epi32(x, 23);
        __m256i q = _mm256_sub_epi32(_mm256_srli_epi32(x, 13), V8(112 << 10));
        q = _mm256_sub_epi32(q, _mm256_and_si256(_mm256_cmpeq_epi32(e, V8(255)), V8(112 << 10)));
        __m256i m = _mm256_or_si256(_mm256_and_si256(x, V8(0x7fffff)), V8(0x800000));
        __m256i sub = _mm256_srlv_epi32(m, _mm256_sub_epi32(V8(126), e));
        q = _mm256_blendv_epi8(q, sub, _mm256_cmpgt_epi32(V8(113), e));
        _mm256_storeu_si256((__m256i *)(out[ENCODE] + i), _mm256_or_si256(q, sign));
    }
}

__attribute__((target("avx512f")))
static void half512(const uint32_t *in, Block out[])
{
    for (size_t i = 0; i < N; i += 16) {
        __m512i h = _mm512_loadu_si512(in + i);
        __m512i sign = _mm512_and_si512(h, V16(0x8000));
        __m512i mag = _mm512_and_si512(h, V16(0x7fff));
        __mmask16 special = _mm512_cmpgt_epi32_mask(mag, V16(0x7bff));
        __m512i f = _mm512_slli_epi32(mag, 13);
        __m512i bias = _mm512_mask_mov_epi32(V16(112 << 23), special, V16(224 << 23));
        if (_mm512_cmplt_epi32_mask(mag, V16(1024))) {
            for (unsigned j = 0; j < 10; ++j) {
                __mmask16 need = _mm512_cmplt_epi32_mask(f, V16(1 << 23));
                f = _mm512_mask_add_epi32(f, need, f, f);
                bias = _mm512_mask_sub_epi32(bias, need, bias, V16(1 << 23));
            }
            bias = _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(mag, V16(0)), bias);
        }
        __m512i x = _mm512_add_epi32(bias, f);
        _mm512_storeu_si512(out[DECODE] + i, _mm512_or_si512(x, _mm512_slli_epi32(sign, 16)));

        __m512i e = _mm512_srli_epi32(x, 23);
        __m512i q = _mm512_sub_epi32(_mm512_srli_epi32(x, 13), V16(112 << 10));
        q = _mm512_mask_sub_epi32(q, _mm512_cmpeq_epi32_mask(e, V16(255)), q, V16(112 << 10));
        __m512i m = _mm512_or_si512(_mm512_and_si512(x, V16(0x7fffff)), V16(0x800000));
        q = _mm512_mask_srlv_epi32(q, _mm512_cmplt_epi32_mask(e, V16(113)), m,
                                    _mm512_sub_epi32(V16(126), e));
        _mm512_storeu_si512(out[ENCODE] + i, _mm512_or_si512(q, sign));
    }
}
#endif

static const struct {
    const char *name;
    Kernel narrow, half;
} engines[] = {
    {"scalar", narrow_scalar, half_scalar},
#ifdef X86_VECTORS
    {"AVX2", narrow256, half256},
    {"AVX512F", narrow512, half512},
#endif
};

static int equal(Block got[], Block expected[], size_t fields)
{
    return memcmp(got, expected, fields * sizeof(Block)) == 0;
}

static int verify(int level, int half, Block in, Block expected[])
{
    Block got[NARROW_FIELDS];
    size_t fields = half ? HALF_FIELDS : NARROW_FIELDS;
    for (int k = 0; k <= level; ++k) {
        Kernel convert = half ? engines[k].half : engines[k].narrow;
        /* No valid result has both a nonzero upper half and low bit. */
        memset(got, 0xa5, fields * sizeof(Block));
        convert(in, got);
        if (!equal(got, expected, fields)) {
            for (size_t j = 0; j < fields; ++j)
                for (size_t i = 0; i < N; ++i)
                    if (got[j][i] != expected[j][i]) {
                        fprintf(stderr, "%s FP%d input=%08" PRIx32 " field=%zu"
                                " expected=%08" PRIx32 " got=%08" PRIx32 "\n",
                                engines[k].name, half ? 16 : 32, in[i], j,
                                expected[j][i], got[j][i]);
                        return 1;
                    }
            return 1;
        }
    }
    return 0;
}

int check_bits(int level, int full)
{
    if ((unsigned)level >= sizeof engines / sizeof *engines)
        return 1;
    Block in, expected[NARROW_FIELDS];
    for (size_t base = 0; base < 65536; base += N) {
        for (size_t i = 0; i < N; ++i) {
            in[i] = (uint32_t)(base + i);
            expected[DECODE][i] = reference16(in[i]);
            expected[ENCODE][i] = in[i];
        }
        if (verify(level, 1, in, expected))
            return 1;
    }

    uint64_t total = 0;
    if (full) {
        /* Both grids have spacing divisible by 2*N in raw binary32
           words. All rounding transitions, midpoint ties and infinities
           are at block starts. The interior has one constant answer. */
        for (; total < (UINT64_C(1) << 32); total += N) {
            uint32_t start = (uint32_t)total;
            in[0] = start;
            in[1] = start + 1;
            reference32(in[0], expected, 0);
            reference32(in[1], expected, 1);
            for (size_t i = 2; i < N; ++i) {
                in[i] = start + (uint32_t)i;
                expected[BF16][i] = expected[BF16][1];
                expected[TF_TRUNC][i] = expected[TF_TRUNC][1];
                expected[TF_NEAR][i] = expected[TF_NEAR][1];
            }
            if (verify(level, 0, in, expected))
                return 1;
        }
    } else {
        const uint32_t suffix[] = {0, 1, 4095, 4096, 4097, 8190, 8191};
        for (uint32_t prefix = 0; prefix < (1u << 19); ++prefix) {
            for (size_t j = 0; j < sizeof suffix / sizeof *suffix; ++j) {
                size_t i = total++ % N;
                in[i] = (prefix << 13) | suffix[j];
                reference32(in[i], expected, i);
                if (i == N - 1 && verify(level, 0, in, expected))
                    return 1;
            }
        }
    }
    printf("bits FP16=65536 FP32=%" PRIu64 " engines=%d differing_bits=0\n",
           total, level + 1);
    return 0;
}

/* Deterministic mixed exponents for benchmarks and fault injection. */
static void prepare(int half, Block in, Block expected[])
{
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t u = i * UINT32_C(2654435761);
        if (half) {
            in[i] = u >> 16;
            expected[DECODE][i] = reference16(in[i]);
            expected[ENCODE][i] = in[i];
        } else {
            in[i] = u;
            reference32(in[i], expected, i);
        }
    }
}

int mutate_bits(int level)
{
    if ((unsigned)level >= sizeof engines / sizeof *engines)
        return 1;
    Block in, expected[NARROW_FIELDS], got[NARROW_FIELDS];
    unsigned count = 0;
    for (int half = 0; half <= 1; ++half) {
        prepare(half, in, expected);
        size_t fields = half ? HALF_FIELDS : NARROW_FIELDS;
        for (int k = 0; k <= level; ++k) {
            Kernel convert = half ? engines[k].half : engines[k].narrow;
            memset(got, 0xa5, fields * sizeof(Block));
            convert(in, got);
            if (!equal(got, expected, fields))
                return 1;
            for (size_t j = 0; j < fields; ++j) {
                for (size_t i = 0; i < N; ++i) {
                    for (unsigned bit = 0; bit < 32; ++bit) {
                        got[j][i] ^= UINT32_C(1) << bit;
                        if (equal(got, expected, fields)) {
                            fprintf(stderr, "%s undetected FP%d field=%zu lane=%zu bit=%u\n",
                                    engines[k].name, half ? 16 : 32, j, i, bit);
                            return 1;
                        }
                        got[j][i] ^= UINT32_C(1) << bit;
                        ++count;
                    }
                }
            }
        }
    }
    unsigned total = (level + 1) * N * 32u * (HALF_FIELDS + NARROW_FIELDS);
    printf("bits mutations rejected=%u/%u\n", count, total);
    return count != total;
}

int bench_bits(int level)
{
    if ((unsigned)level >= sizeof engines / sizeof *engines)
        return 1;
    enum { ROUNDS = 9, REPEATS = 4096 };
    Block in, expected[NARROW_FIELDS], got[NARROW_FIELDS];
    for (int half = 0; half <= 1; ++half) {
        prepare(half, in, expected);
        size_t fields = half ? HALF_FIELDS : NARROW_FIELDS;
        double samples[3][ROUNDS];
        for (int r = 0; r < ROUNDS; ++r) {
            for (int engine = 0; engine <= level; ++engine) {
                int k = (engine + r) % (level + 1);
                Kernel volatile convert = half ? engines[k].half : engines[k].narrow;
                struct timespec t0, t1;
                memset(got, 0xa5, fields * sizeof(Block));
                convert(in, got);
                if (clock_gettime(CLOCK_MONOTONIC, &t0))
                    return 1;
                for (int j = 0; j < REPEATS; ++j)
                    convert(in, got);
                if (clock_gettime(CLOCK_MONOTONIC, &t1) || !equal(got, expected, fields))
                    return 1;
                double ns = 1e9 * (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec);
                if (ns <= 0)
                    return 1;
                int pos = r;
                while (pos && samples[k][pos - 1] > ns) {
                    samples[k][pos] = samples[k][pos - 1];
                    --pos;
                }
                samples[k][pos] = ns;
            }
        }
        for (int k = 0; k <= level; ++k) {
            double median = samples[k][ROUNDS / 2];
            printf("bench %-10s %-8s %.3f ns/row %.2fx\n",
                   half ? "fp16" : "narrow", engines[k].name,
                   median / (N * REPEATS), samples[0][ROUNDS / 2] / median);
        }
    }
    return 0;
}
