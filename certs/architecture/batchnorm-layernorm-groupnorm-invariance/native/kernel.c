/* Compile this translation unit three times. No vector ISA is required by
   the caller, which checks for CPU and operating system support first. */
#include "norm.h"

#if LANES != 1
#include <immintrin.h>

#if LANES == 8
typedef __m256i vec;
#define V(op) _mm256_##op
#define load(p) _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define store(p, v) _mm256_storeu_si256((__m256i *)(void *)(p), (v))
#define zero() _mm256_setzero_si256()
static int unequal(vec a, vec b)
{
    return _mm256_movemask_epi8(_mm256_cmpeq_epi32(a, b)) != -1;
}
#elif LANES == 16
typedef __m512i vec;
#define V(op) _mm512_##op
#define load(p) _mm512_loadu_si512(p)
#define store(p, v) _mm512_storeu_si512((p), (v))
#define zero() _mm512_setzero_si512()
static int unequal(vec a, vec b)
{
    return _mm512_cmpneq_epi32_mask(a, b) != 0;
}
#else
#error unsupported lane count
#endif

/* Widen before squaring, including the odd lanes. All products are signed. */
static vec squares(vec a)
{
    const vec odd = V(srli_epi64)(a, 32);
    return V(add_epi64)(V(mul_epi32)(a, a), V(mul_epi32)(odd, odd));
}

static int64_t reduce64(vec a)
{
    int64_t lanes[LANES / 2], s = 0;
    store(lanes, a);
    for (size_t j = 0; j < LANES / 2; ++j)
        s += lanes[j];
    return s;
}
#endif

static int measure(size_t n, const int32_t *x, struct moments *m, int32_t *r)
{
    const int32_t count = (int32_t)n;
    int32_t sum = 0;
    int64_t energy = 0, centred = 0;
    size_t i = 0;
#if LANES != 1
    const vec limit = V(set1_epi32)(MAX_VALUE);
    vec sums = zero(), energies = zero();
    for (; i + LANES <= n; i += LANES) {
        const vec a = load(x + i);
        /* Clamping for comparison also rejects INT32_MIN. */
        const vec clipped = V(min_epi32)(limit, V(max_epi32)(V(set1_epi32)(-MAX_VALUE), a));
        if (unequal(a, clipped))
            return 0;
        sums = V(add_epi32)(sums, a);
        energies = V(add_epi64)(energies, squares(a));
    }
    int32_t partial[LANES];
    store(partial, sums);
    for (size_t j = 0; j < LANES; ++j)
        sum += partial[j];
    energy = reduce64(energies);
#endif
    for (; i < n; ++i) {
        if (x[i] < -MAX_VALUE || x[i] > MAX_VALUE)
            return 0;
        sum += x[i];
        energy += (int64_t)x[i] * x[i];
    }

    /* The second pass retains the complete signed direction. */
    i = 0;
#if LANES != 1
    vec distances = zero();
    for (; i + LANES <= n; i += LANES) {
        const vec nx = V(mullo_epi32)(V(set1_epi32)(count), load(x + i));
        const vec d = V(sub_epi32)(nx, V(set1_epi32)(sum));
        store(r + i, d);
        distances = V(add_epi64)(distances, squares(d));
    }
    centred = reduce64(distances);
#endif
    for (; i < n; ++i) {
        r[i] = count * x[i] - sum;
        centred += (int64_t)r[i] * r[i];
    }

    /* Compare two independent forms of the scatter on a common scale. */
    m->sum = sum;
    m->energy = energy;
    const int64_t scatter = count * energy - (int64_t)sum * sum;
    m->population = scatter * (count - 1);
    m->corrected = centred;
    /* The common factor cancels before a cross product can overflow. */
    return m->corrected == count * scatter && m->corrected - m->population == scatter;
}

static int proportional(size_t n, int gain, const int32_t *x, const int32_t *y)
{
    size_t i = 0;
#if LANES != 1
    const vec scale = V(set1_epi32)(gain);
    for (; i + LANES <= n; i += LANES) {
        if (unequal(V(mullo_epi32)(scale, load(x + i)), load(y + i)))
            return 0;
    }
#endif
    for (; i < n; ++i)
        if (gain * x[i] != y[i])
            return 0;
    return 1;
}

int IMPLEMENTATION(enum family family, size_t n, int gain, int shift,
                   const int32_t *x, const int32_t *y, struct evidence *out)
{
    if (family < LAYER || family > RMS || n < 2 || n > MAX_N ||
        gain < 1 || gain > MAX_GAIN || shift < -MAX_VALUE || shift > MAX_VALUE ||
        (family == RMS && shift != 0) || !x || !y || !out)
        return 0;

    struct moments *a = &out->input, *b = &out->image;
    if (!measure(n, x, a, out->residual[0]) ||
        !measure(n, y, b, out->residual[1]))
        return 0;
    if (b->sum != gain * a->sum + (int64_t)n * shift)
        return 0;

    if (family == RMS)
        return a->energy > 0 && b->energy == gain * gain * a->energy &&
               proportional(n, gain, x, y);
    /* Check directions first. Once they agree the scaled sum of squares
       equals that of the bounded image, even for a hostile input pair. */
    return a->corrected > 0 && proportional(n, gain, out->residual[0], out->residual[1]) &&
           b->corrected == gain * gain * a->corrected;
}
