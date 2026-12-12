#include <immintrin.h>
#include "kernels.h"

#if defined(__AVX512F__)
typedef __m512i vec;
enum { WIDTH = 16 };
#define load(p) _mm512_loadu_si512(p)
#define store(p, a) _mm512_storeu_si512(p, a)
#define broadcast _mm512_set1_epi32
#define add _mm512_add_epi32
#define sub _mm512_sub_epi32
#define mul _mm512_mullo_epi32
#define minimum _mm512_min_epi32
#define gather(p, i) _mm512_i32gather_epi32(i, p, 4)
#elif defined(__AVX2__)
typedef __m256i vec;
enum { WIDTH = 8 };
#define load(p) _mm256_loadu_si256((const void *)(p))
#define store(p, a) _mm256_storeu_si256((void *)(p), a)
#define broadcast _mm256_set1_epi32
#define add _mm256_add_epi32
#define sub _mm256_sub_epi32
#define mul _mm256_mullo_epi32
#define minimum _mm256_min_epi32
#define gather(p, i) _mm256_i32gather_epi32(p, i, 4)
#else
#error "Build this translation unit for AVX2 or AVX-512F"
#endif

static void setup(size_t n, const int32_t *c, const int32_t *x, int32_t *table)
{
    size_t k = 0;
    for (; k + WIDTH <= n; k += WIDTH) {
        vec sum = broadcast(0);
        for (size_t j = 0; j < DIM; ++j)
            sum = add(sum, mul(broadcast(x[j]), load(c + j*n+k)));
        store(table + k, sum);
    }
    for (; k < n; ++k) {
        int32_t sum = 0;
        for (size_t j = 0; j < DIM; ++j)
            sum += x[j] * c[j*n+k];
        table[k] = sum;
    }
}

static void gemv(size_t n, size_t m, size_t g, const int32_t *table,
                 const int32_t *index, int32_t *y)
{
    size_t h = 0;
    for (; h + WIDTH <= g; h += WIDTH) {
        vec sum = gather(table, load(index + h));
        if (m == 2)
            sum = add(sum, gather(table + n, load(index + g+h)));
        store(y + h, sum);
    }
    for (; h < g; ++h) {
        int32_t sum = table[index[h]];
        if (m == 2)
            sum += table[n + (size_t)index[g+h]];
        y[h] = sum;
    }
}

static size_t nearest(size_t n, const int32_t *c, const int32_t *q, int32_t *dist)
{
    vec mins = broadcast(INT32_MAX);
    size_t k = 0;
    for (; k + WIDTH <= n; k += WIDTH) {
        vec sum = broadcast(0);
        for (size_t j = 0; j < DIM; ++j) {
            const vec delta = sub(broadcast(q[j]), load(c + j*n+k));
            sum = add(sum, mul(delta, delta));
        }
        mins = minimum(mins, sum);
        store(dist + k, sum);
    }
    int32_t lanes[WIDTH];
    store(lanes, mins);
    int32_t low = lanes[0];
    for (size_t i = 1; i < WIDTH; ++i)
        if (lanes[i] < low)
            low = lanes[i];
    for (; k < n; ++k) {
        int32_t sum = 0;
        for (size_t j = 0; j < DIM; ++j) {
            const int32_t delta = q[j] - c[j*n+k];
            sum += delta * delta;
        }
        dist[k] = sum;
        if (sum < low)
            low = sum;
    }
    /* Resolve ties by codeword index, independent of lane and tail position. */
    const vec target = broadcast(low);
    k = 0;
    for (; k + WIDTH <= n; k += WIDTH) {
#if defined(__AVX512F__)
        unsigned mask = _mm512_cmpeq_epi32_mask(load(dist+k), target);
        if (mask)
            return k + (unsigned)__builtin_ctz(mask);
#else
        vec hits = _mm256_cmpeq_epi32(load(dist+k), target);
        unsigned mask = (unsigned)_mm256_movemask_epi8(hits);
        if (mask)
            return k + (unsigned)__builtin_ctz(mask) / 4;
#endif
    }
    for (; k < n; ++k)
        if (dist[k] == low)
            return k;
    return n;  /* Unreachable for a non-empty book. */
}

#if defined(__AVX512F__)
const struct kernels avx512f = {"avx512f", setup, gemv, nearest};
#else
const struct kernels avx2 = {"avx2", setup, gemv, nearest};
#endif
