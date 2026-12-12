#include "kernels.h"

#include <immintrin.h>

enum { LOW = 5680, HIGH = LOW * 32, SPAN = HIGH - LOW };

/* The largest rate numerator is below 2^39. Phase products are below
 * 2^57. A rotation denominator is at most 2^21, and each rotated
 * component numerator is below 2^30 in magnitude, so the sum of two
 * products fits in int64_t. Both vector paths use widening 32x32
 * multiplication and split the rate into two limbs for the phases. */
static void scalar_range(const struct inputs *in, struct outputs *out, size_t i, size_t count)
{
    for (; i < count; ++i) {
        const int64_t x = in->col[X][i], s = in->col[S][i];
        const int64_t y = 113 * x;
        const int64_t p = y <= LOW ? 0 : y >= HIGH ? SPAN : y - LOW;
        const int64_t num = x * (SPAN + (s - 1) * p);
        out->col[BAND][i] = (y > LOW) + (y >= HIGH);
        out->col[NUM][i] = num;
        out->col[DEN][i] = INT64_C(32768) * SPAN * s;
        out->col[M_NUM][i] = num * in->col[M][i];
        out->col[N_NUM][i] = num * in->col[N][i];
        out->col[COEFF_C][i] = x * (y <= LOW ? 248 : y >= HIGH ? 248 * s : 8 * (32 - s));
        out->col[COEFF_D][i] = (y > LOW && y < HIGH) ? (s - 1) * x * x : 0;

        const int64_t u = in->col[U][i], v = in->col[V][i];
        const int64_t a = in->col[A][i], b = in->col[B][i];
        const int64_t cq = u * u - v * v, sq = 2 * u * v;
        const int64_t ck = a * a - b * b, sk = 2 * a * b;
        const int64_t rx = cq * in->col[QX][i] - sq * in->col[QY][i];
        const int64_t ry = sq * in->col[QX][i] + cq * in->col[QY][i];
        const int64_t sx = ck * in->col[KX][i] - sk * in->col[KY][i];
        const int64_t sy = sk * in->col[KX][i] + ck * in->col[KY][i];
        const int64_t rd = u * u + v * v, sd = a * a + b * b;
        out->col[RX][i] = rx;
        out->col[RY][i] = ry;
        out->col[RD][i] = rd;
        out->col[SX][i] = sx;
        out->col[SY][i] = sy;
        out->col[SD][i] = sd;
        out->col[DOT_NUM][i] = rx * sx + ry * sy;
        out->col[DOT_DEN][i] = rd * sd;
    }
}

static void scalar(const struct inputs *in, struct outputs *out, size_t count)
{
    scalar_range(in, out, 0, count);
}

#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))

AVX2 static inline __m256i phase4(__m256i num, __m256i position)
{
    const __m256i lo = _mm256_mul_epu32(num, position);
    const __m256i hi = _mm256_mul_epu32(_mm256_srli_epi64(num, 32), position);
    return _mm256_add_epi64(lo, _mm256_slli_epi64(hi, 32));
}

AVX2 static inline void rotate4(__m256i u, __m256i v, __m256i x, __m256i y,
                                __m256i *rx, __m256i *ry, __m256i *rd)
{
    const __m256i uu = _mm256_mul_epi32(u, u), vv = _mm256_mul_epi32(v, v);
    const __m256i c = _mm256_sub_epi64(uu, vv);
    const __m256i s = _mm256_slli_epi64(_mm256_mul_epi32(u, v), 1);
    *rx = _mm256_sub_epi64(_mm256_mul_epi32(c, x), _mm256_mul_epi32(s, y));
    *ry = _mm256_add_epi64(_mm256_mul_epi32(s, x), _mm256_mul_epi32(c, y));
    *rd = _mm256_add_epi64(uu, vv);
}

AVX2 static void avx2(const struct inputs *in, struct outputs *out, size_t count)
{
#define LOAD4(f) _mm256_loadu_si256((const __m256i_u *)&in->col[f][i])
#define STORE4(f, v) _mm256_storeu_si256((__m256i_u *)&out->col[f][i], (v))
#define CONST4(x) _mm256_set1_epi64x(x)
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m256i x = LOAD4(X), s = LOAD4(S), delta = _mm256_sub_epi64(s, CONST4(1));
        const __m256i y = _mm256_mul_epi32(x, CONST4(113));
        const __m256i above = _mm256_cmpgt_epi64(y, CONST4(LOW));
        const __m256i high = _mm256_cmpgt_epi64(y, CONST4(HIGH - 1));
        const __m256i mid = _mm256_xor_si256(above, high);
        const __m256i p = _mm256_or_si256(_mm256_and_si256(high, CONST4(SPAN)),
                          _mm256_and_si256(mid, _mm256_sub_epi64(y, CONST4(LOW))));
        const __m256i scale = _mm256_add_epi64(CONST4(SPAN), _mm256_mul_epi32(delta, p));
        const __m256i num = _mm256_mul_epi32(x, scale);
        STORE4(BAND, _mm256_sub_epi64(CONST4(0), _mm256_add_epi64(above, high)));
        STORE4(NUM, num);
        STORE4(DEN, _mm256_slli_epi64(_mm256_mul_epi32(s, CONST4(SPAN)), 15));
        STORE4(M_NUM, phase4(num, LOAD4(M)));
        STORE4(N_NUM, phase4(num, LOAD4(N)));

        const __m256i ramp = _mm256_and_si256(x, mid);
        const __m256i edge = _mm256_blendv_epi8(CONST4(248), _mm256_mul_epi32(s, CONST4(248)), high);
        const __m256i slope = _mm256_slli_epi64(_mm256_sub_epi64(CONST4(32), s), 3);
        STORE4(COEFF_C, _mm256_mul_epi32(x, _mm256_blendv_epi8(edge, slope, mid)));
        STORE4(COEFF_D, _mm256_mul_epi32(delta, _mm256_mul_epi32(ramp, ramp)));

        __m256i rx, ry, rd, sx, sy, sd;
        rotate4(LOAD4(U), LOAD4(V), LOAD4(QX), LOAD4(QY), &rx, &ry, &rd);
        rotate4(LOAD4(A), LOAD4(B), LOAD4(KX), LOAD4(KY), &sx, &sy, &sd);
        STORE4(RX, rx);
        STORE4(RY, ry);
        STORE4(RD, rd);
        STORE4(SX, sx);
        STORE4(SY, sy);
        STORE4(SD, sd);
        STORE4(DOT_NUM, _mm256_add_epi64(_mm256_mul_epi32(rx, sx), _mm256_mul_epi32(ry, sy)));
        STORE4(DOT_DEN, _mm256_mul_epi32(rd, sd));
    }
    scalar_range(in, out, i, count);
#undef LOAD4
#undef STORE4
#undef CONST4
}

AVX512F static inline __m512i phase8(__m512i num, __m512i position)
{
    const __m512i lo = _mm512_mul_epu32(num, position);
    const __m512i hi = _mm512_mul_epu32(_mm512_srli_epi64(num, 32), position);
    return _mm512_add_epi64(lo, _mm512_slli_epi64(hi, 32));
}

AVX512F static inline void rotate8(__m512i u, __m512i v, __m512i x, __m512i y,
                                   __m512i *rx, __m512i *ry, __m512i *rd)
{
    const __m512i uu = _mm512_mul_epi32(u, u), vv = _mm512_mul_epi32(v, v);
    const __m512i c = _mm512_sub_epi64(uu, vv);
    const __m512i s = _mm512_slli_epi64(_mm512_mul_epi32(u, v), 1);
    *rx = _mm512_sub_epi64(_mm512_mul_epi32(c, x), _mm512_mul_epi32(s, y));
    *ry = _mm512_add_epi64(_mm512_mul_epi32(s, x), _mm512_mul_epi32(c, y));
    *rd = _mm512_add_epi64(uu, vv);
}

AVX512F static void avx512f(const struct inputs *in, struct outputs *out, size_t count)
{
#define LOAD8(f) _mm512_loadu_si512(&in->col[f][i])
#define STORE8(f, v) _mm512_storeu_si512(&out->col[f][i], (v))
#define CONST8(x) _mm512_set1_epi64(x)
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m512i x = LOAD8(X), s = LOAD8(S), delta = _mm512_sub_epi64(s, CONST8(1));
        const __m512i y = _mm512_mul_epi32(x, CONST8(113));
        const __mmask8 above = _mm512_cmpgt_epi64_mask(y, CONST8(LOW));
        const __mmask8 high = _mm512_cmpge_epi64_mask(y, CONST8(HIGH));
        const __mmask8 mid = above ^ high;
        const __m512i p = _mm512_mask_mov_epi64(_mm512_maskz_sub_epi64(above, y, CONST8(LOW)),
                                                high, CONST8(SPAN));
        const __m512i scale = _mm512_add_epi64(CONST8(SPAN), _mm512_mul_epi32(delta, p));
        const __m512i num = _mm512_mul_epi32(x, scale);
        STORE8(BAND, _mm512_mask_mov_epi64(_mm512_maskz_mov_epi64(above, CONST8(1)), high, CONST8(2)));
        STORE8(NUM, num);
        STORE8(DEN, _mm512_slli_epi64(_mm512_mul_epi32(s, CONST8(SPAN)), 15));
        STORE8(M_NUM, phase8(num, LOAD8(M)));
        STORE8(N_NUM, phase8(num, LOAD8(N)));

        const __m512i ramp = _mm512_maskz_mov_epi64(mid, x);
        const __m512i edge = _mm512_mask_mul_epi32(CONST8(248), high, s, CONST8(248));
        const __m512i slope = _mm512_slli_epi64(_mm512_sub_epi64(CONST8(32), s), 3);
        STORE8(COEFF_C, _mm512_mul_epi32(x, _mm512_mask_mov_epi64(edge, mid, slope)));
        STORE8(COEFF_D, _mm512_mul_epi32(delta, _mm512_mul_epi32(ramp, ramp)));

        __m512i rx, ry, rd, sx, sy, sd;
        rotate8(LOAD8(U), LOAD8(V), LOAD8(QX), LOAD8(QY), &rx, &ry, &rd);
        rotate8(LOAD8(A), LOAD8(B), LOAD8(KX), LOAD8(KY), &sx, &sy, &sd);
        STORE8(RX, rx);
        STORE8(RY, ry);
        STORE8(RD, rd);
        STORE8(SX, sx);
        STORE8(SY, sy);
        STORE8(SD, sd);
        STORE8(DOT_NUM, _mm512_add_epi64(_mm512_mul_epi32(rx, sx), _mm512_mul_epi32(ry, sy)));
        STORE8(DOT_DEN, _mm512_mul_epi32(rd, sd));
    }
    scalar_range(in, out, i, count);
#undef LOAD8
#undef STORE8
#undef CONST8
}

size_t engines(const struct engine *list[MAX_ENGINES])
{
    static const struct engine implementations[] = {
        {"scalar", scalar}, {"avx2", avx2}, {"avx512f", avx512f}
    };
    size_t n = 0;
    list[n++] = &implementations[0];
    if (__builtin_cpu_supports("avx2"))
        list[n++] = &implementations[1];
    if (__builtin_cpu_supports("avx512f"))
        list[n++] = &implementations[2];
    return n;
}

const struct engine *evaluate(const struct inputs *in, struct outputs *out, size_t count)
{
    if (!in || !out || count > CAPACITY)
        return NULL;
    for (size_t i = 0; i < count; ++i) {
        if (in->col[X][i] < 1 || in->col[X][i] > 32768 ||
            in->col[S][i] < 2 || in->col[S][i] > 64 ||
            in->col[M][i] < 0 || in->col[M][i] > 262144 ||
            in->col[N][i] < 0 || in->col[N][i] > 262144 ||
            (!in->col[U][i] && !in->col[V][i]) ||
            (!in->col[A][i] && !in->col[B][i]))
            return NULL;
        for (int j = U; j <= B; ++j)
            if (in->col[j][i] < -1024 || in->col[j][i] > 1024)
                return NULL;
        for (int j = QX; j <= KY; ++j)
            if (in->col[j][i] < -255 || in->col[j][i] > 255)
                return NULL;
    }
    const struct engine *list[MAX_ENGINES];
    const size_t n = engines(list);
    list[n-1]->run(in, out, count);
    return list[n-1];
}
