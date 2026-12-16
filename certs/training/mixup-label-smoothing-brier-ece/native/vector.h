/* Included twice by kernels.c. A comparison selects all bits of a lane
   on success and none on failure. Values fit signed 32 bits throughout. */
#if LANES == 8
#define LOAD(ptr) ((Vec)_mm256_loadu_si256((const __m256i_u *)(ptr)))
#define STORE(ptr, v) _mm256_storeu_si256((__m256i_u *)(ptr), (__m256i)(v))
#define ABS(v) ((Vec)_mm256_abs_epi32((__m256i)(v)))
__attribute__((target("avx2")))
void avx2(size_t n, const int32_t *restrict in, int32_t *restrict out)
#elif LANES == 16
#define LOAD(ptr) ((Vec)_mm512_loadu_si512(ptr))
#define STORE(ptr, v) _mm512_storeu_si512(ptr, (__m512i)(v))
#define ABS(v) ((Vec)_mm512_abs_epi32((__m512i)(v)))
__attribute__((target("avx512f")))
void avx512f(size_t n, const int32_t *restrict in, int32_t *restrict out)
#endif
{
    typedef int32_t Vec __attribute__((vector_size(LANES * sizeof(int32_t))));
    size_t i = 0;
    for (; n - i >= LANES; i += LANES) {
        const Vec p = LOAD(in + i), u = LOAD(in + n + i);
        const Vec q = LOAD(in + 2*n + i), r = LOAD(in + 3*n + i);
        const Vec s = LOAD(in + 4*n + i), l = LOAD(in + 5*n + i);
        const Vec x = LOAD(in + 6*n + i), y = LOAD(in + 7*n + i);
        const Vec m = (q + r) >> 1;
        const Vec a = p - q, b = u - r;
        STORE(out + i, p*p + u*u - 2*(p*q + u*r) + D*(q + r));
        /* Pool equal forecasts by removing their within-bin variation
           from both reliability and resolution. */
        const Vec spread = (q - m)*(q - m) + (r - m)*(r - m);
        const Vec pooled = (p == u) & spread;
        STORE(out + 1*n + i, a*a + b*b - pooled);
        STORE(out + 2*n + i, spread - pooled);
        STORE(out + 3*n + i, 2*m*(D - m));

        /* Subtract one for certainty so the final bin includes 1. */
        const Vec bp = (p >> 4) + (p == D);
        const Vec bu = (u >> 4) + (u == D);
        STORE(out + 4*n + i, bp);
        STORE(out + 5*n + i, bu);
        const Vec same = bp == bu;
        STORE(out + 6*n + i, (same & ABS(a + b)) | (~same & (ABS(a) + ABS(b))));

        /* Select the probability of each of the four outcomes, then
           multiply in pairs to shorten the dependency chain. */
#define FACTOR(v, t) (((q > (t)) & (v)) | ((q <= (t)) & (D - (v))))
        const Vec p01 = FACTOR(p, 0) * FACTOR(p, 32);
        const Vec p23 = FACTOR(p, 64) * FACTOR(p, 96);
        const Vec q01 = FACTOR(q, 0) * FACTOR(q, 32);
        const Vec q23 = FACTOR(q, 64) * FACTOR(q, 96);
#undef FACTOR
        STORE(out + 7*n + i, p01 * p23);
        STORE(out + 8*n + i, q01 * q23);

        const Vec target = D - s, error = p - target;
        STORE(out + 9*n + i, target);
        STORE(out + 10*n + i, 2*error*error);
        STORE(out + 11*n + i, 2*s*s);
        STORE(out + 12*n + i, D*(q - p) + s*(2*p - D));

        const Vec other = D - l;
        STORE(out + 13*n + i, l*l + other*other);
        STORE(out + 14*n + i, 2*l*other);
        STORE(out + 15*n + i, (l - other)*(3*x - 2*y) + 5*D);
        STORE(out + 16*n + i, (l == D/2) & 1);

        const Vec tx = (l + 1)*x, ty = (l + 1)*y;
        STORE(out + 17*n + i, ((x > y) & 1) | ((x > 0) & 2) | ((y > 0) & 4)
              | ((x == y) & 8) | ((x == 0) & 16) | ((y == 0) & 32));
        STORE(out + 18*n + i, ((tx > ty) & 1) | ((tx > 0) & 2) | ((ty > 0) & 4)
              | ((tx == ty) & 8) | ((tx == 0) & 16) | ((ty == 0) & 32));
        STORE(out + 19*n + i, 2*a*a);
        STORE(out + 20*n + i, target*target + s*s);

        /* Translate by eight binary32 steps to keep all shifts unsigned
           in value. Bias half-way cases towards the even significand. */
        const Vec offset = x + 32;
        const Vec bias = 1 + ((offset >> 2) & 1);
        const Vec word = (THREE_QUARTERS - 8) + ((offset + bias) >> 2);
        STORE(out + 21*n + i, 3 + (x < 0));
        STORE(out + 22*n + i, word);
        STORE(out + 23*n + i, 3 + (word < THREE_QUARTERS));
        STORE(out + 24*n + i, ((y < 0) & (7500000 + y)) | ((y >= 0) & (17500000 - y)));
        STORE(out + 25*n + i, y*(y - 10000000));
    }
    scalar_span(i, n, in, out);
}

#undef LOAD
#undef STORE
#undef ABS
