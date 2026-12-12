#include "engine.h"

static int scalar_rotation(size_t i, size_t n)
{
    int64_t bad = 0;
    for (; i < n; ++i) {
        const int64_t a = rot.a[i], b = rot.b[i], d = rot.d[i];
        const int64_t x = rot.x[i], e = rot.e[i];
        const int64_t xt = a*x + b*e, v = a*e - b*x;
        bad |= (a*a + b*b) ^ (d*d);
        bad |= xt ^ rot.xt[i];
        bad |= v ^ rot.v[i];
        bad |= (rot.xt[i] - b*e) ^ (a*x);
        bad |= (rot.xt[i] - a*x) ^ (b*e);
        bad |= (xt*xt + v*v) ^ ((x*x + e*e)*d*d);
        bad |= (a*xt - b*v) ^ (d*d*x);
        bad |= (b*xt + a*v) ^ (d*d*e);
    }
    return bad == 0;
}

static int scalar_variance(size_t i, size_t n)
{
    int64_t bad = 0;
    for (; i < n; ++i) {
        const int64_t p = step.p2[i], q = step.q2[i], r = step.r2[i];
        const int64_t a = step.a2[i], b = step.b2[i], d = step.d2[i];
        const int64_t k = step.k2[i];
        const int64_t loss = p*d - a*r;
        const int64_t post = loss*q*d, beta = loss*r*b;
        bad |= (p+q) ^ r;
        bad |= (a+b) ^ d;
        bad |= post ^ step.posterior[i];
        bad |= beta ^ step.beta[i];
        bad |= (post <= 0) | (beta <= post);
        bad |= (k < 0) | (k > H) | (step.drift[i] < 0);
        bad |= (step.drift[i] + k*q*loss) ^ (H*q*p*b);
    }
    return bad == 0;
}

static int rotate(size_t n) { return scalar_rotation(0, n); }
static int variance(size_t n) { return scalar_variance(0, n); }

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define X86_TARGETS
#include <immintrin.h>
#include <string.h>

#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

typedef __m256i v4;
typedef __m512i v8;

/* Widen packed inputs. Each signed multiplication consumes the low 32 bits
   of each lane and returns a full 64-bit product, including on AVX-512F. */
static inline AVX2 v4 widen4(const int32_t *p)
{
    __m128i words;
    memcpy(&words, p, sizeof words);
    return _mm256_cvtepi32_epi64(words);
}

static inline AVX2 v4 read4(const int64_t *p)
{
    v4 words;
    memcpy(&words, p, sizeof words);
    return words;
}

static inline AVX2 v4 mul4(v4 a, v4 b) { return _mm256_mul_epi32(a, b); }

static AVX2 int rotate4(size_t n)
{
    v4 bad = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const v4 x = widen4(rot.x+i), e = widen4(rot.e+i);
        const v4 a = widen4(rot.a+i), b = widen4(rot.b+i), d = widen4(rot.d+i);
        const v4 xt = mul4(a,x) + mul4(b,e), v = mul4(a,e) - mul4(b,x);
        const v4 dx = mul4(d,x), de = mul4(d,e);
        bad |= (mul4(a,a) + mul4(b,b)) ^ mul4(d,d);
        bad |= xt ^ read4(rot.xt+i);
        bad |= v ^ read4(rot.v+i);
        bad |= (read4(rot.xt+i) - mul4(b,e)) ^ mul4(a,x);
        bad |= (read4(rot.xt+i) - mul4(a,x)) ^ mul4(b,e);
        bad |= (mul4(xt,xt) + mul4(v,v)) ^ (mul4(dx,dx) + mul4(de,de));
        bad |= (mul4(a,xt) - mul4(b,v)) ^ mul4(d,dx);
        bad |= (mul4(b,xt) + mul4(a,v)) ^ mul4(d,de);
    }
    return _mm256_testz_si256(bad, bad) && scalar_rotation(i, n);
}

static AVX2 int variance4(size_t n)
{
    const v4 zero = _mm256_setzero_si256(), h = _mm256_set1_epi64x(H);
    v4 bad = zero;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const v4 p = widen4(step.p2+i), q = widen4(step.q2+i), r = widen4(step.r2+i);
        const v4 a = widen4(step.a2+i), b = widen4(step.b2+i), d = widen4(step.d2+i);
        const v4 k = widen4(step.k2+i), drift = read4(step.drift+i);
        const v4 loss = mul4(p,d) - mul4(a,r);
        const v4 post = mul4(mul4(q,d),loss), beta = mul4(mul4(r,b),loss);
        bad |= (p+q) ^ r;
        bad |= (a+b) ^ d;
        bad |= post ^ read4(step.posterior+i);
        bad |= beta ^ read4(step.beta+i);
        bad |= ~_mm256_cmpgt_epi64(post, zero);
        bad |= ~_mm256_cmpgt_epi64(beta, post);
        bad |= _mm256_cmpgt_epi64(zero, k) | _mm256_cmpgt_epi64(k, h);
        bad |= _mm256_cmpgt_epi64(zero, drift);
        bad |= (drift + mul4(mul4(k,q),loss)) ^ mul4(mul4(h,q),mul4(p,b));
    }
    return _mm256_testz_si256(bad, bad) && scalar_variance(i, n);
}

static inline AVX512 v8 widen8(const int32_t *p)
{
    __m256i words;
    memcpy(&words, p, sizeof words);
    return _mm512_cvtepi32_epi64(words);
}

static inline AVX512 v8 mul8(v8 a, v8 b) { return _mm512_mul_epi32(a, b); }

static AVX512 int rotate8(size_t n)
{
    v8 bad = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const v8 x = widen8(rot.x+i), e = widen8(rot.e+i);
        const v8 a = widen8(rot.a+i), b = widen8(rot.b+i), d = widen8(rot.d+i);
        const v8 xt = mul8(a,x) + mul8(b,e), v = mul8(a,e) - mul8(b,x);
        const v8 dx = mul8(d,x), de = mul8(d,e), d2 = mul8(d,d);
        bad |= (mul8(a,a) + mul8(b,b)) ^ d2;
        bad |= xt ^ _mm512_loadu_si512(rot.xt+i);
        bad |= v ^ _mm512_loadu_si512(rot.v+i);
        bad |= (_mm512_loadu_si512(rot.xt+i) - mul8(b,e)) ^ mul8(a,x);
        bad |= (_mm512_loadu_si512(rot.xt+i) - mul8(a,x)) ^ mul8(b,e);
        bad |= (mul8(xt,xt) + mul8(v,v)) ^ (mul8(dx,dx) + mul8(de,de));
        bad |= (mul8(a,xt) - mul8(b,v)) ^ mul8(d2,x);
        bad |= (mul8(b,xt) + mul8(a,v)) ^ mul8(d2,e);
    }
    return !_mm512_test_epi64_mask(bad, bad) && scalar_rotation(i, n);
}

static AVX512 int variance8(size_t n)
{
    const v8 zero = _mm512_setzero_si512(), h = _mm512_set1_epi64(H);
    v8 bad = zero;
    __mmask8 invalid = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const v8 p = widen8(step.p2+i), q = widen8(step.q2+i), r = widen8(step.r2+i);
        const v8 a = widen8(step.a2+i), b = widen8(step.b2+i), d = widen8(step.d2+i);
        const v8 k = widen8(step.k2+i), drift = _mm512_loadu_si512(step.drift+i);
        const v8 loss = mul8(p,d) - mul8(a,r);
        const v8 post = mul8(mul8(q,d),loss), beta = mul8(mul8(r,b),loss);
        bad |= (p+q) ^ r;
        bad |= (a+b) ^ d;
        bad |= post ^ _mm512_loadu_si512(step.posterior+i);
        bad |= beta ^ _mm512_loadu_si512(step.beta+i);
        invalid |= _mm512_cmple_epi64_mask(post, zero) | _mm512_cmple_epi64_mask(beta, post);
        invalid |= _mm512_cmplt_epi64_mask(k, zero) | _mm512_cmpgt_epi64_mask(k, h);
        invalid |= _mm512_cmplt_epi64_mask(drift, zero);
        bad |= (drift + mul8(mul8(k,q),loss)) ^ mul8(mul8(h,q),mul8(p,b));
    }
    return !invalid && !_mm512_test_epi64_mask(bad, bad) && scalar_variance(i, n);
}
#endif

size_t detect(struct backend available[3])
{
    size_t n = 0;
    available[n++] = (struct backend){"scalar", rotate, variance};
#ifdef X86_TARGETS
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        available[n++] = (struct backend){"AVX2", rotate4, variance4};
    if (__builtin_cpu_supports("avx512f"))
        available[n++] = (struct backend){"AVX-512F", rotate8, variance8};
#endif
    return n;
}
