#include "kernels.h"

#include <string.h>

#if LANES == 1
#define KERNEL(name) name##_scalar
typedef int32_t lane;
static inline lane add(lane x, lane y) { return x + y; }
static inline lane sub(lane x, lane y) { return x - y; }
static inline lane mul(lane x, lane y) { return x * y; }
static inline lane unscale(lane x, int shift) { return x / (1 << shift); }
#elif LANES == 8
#include <immintrin.h>
#define KERNEL(name) name##_avx2
typedef __m256i lane;
static inline lane add(lane x, lane y) { return _mm256_add_epi32(x, y); }
static inline lane sub(lane x, lane y) { return _mm256_sub_epi32(x, y); }
static inline lane mul(lane x, lane y) { return _mm256_mullo_epi32(x, y); }
static inline lane unscale(lane x, int shift) { return _mm256_srai_epi32(x, shift); }
#elif LANES == 16
#include <immintrin.h>
#define KERNEL(name) name##_avx512
typedef __m512i lane;
static inline lane add(lane x, lane y) { return _mm512_add_epi32(x, y); }
static inline lane sub(lane x, lane y) { return _mm512_sub_epi32(x, y); }
static inline lane mul(lane x, lane y) { return _mm512_mullo_epi32(x, y); }
static inline lane unscale(lane x, int shift) { return _mm512_srai_epi32(x, (unsigned)shift); }
#else
#error "Compile with LANES set to 1, 8 or 16"
#endif

/* Fixed-size copies avoid vector alignment and aliasing assumptions. */
static inline lane load(const int32_t *src)
{
    lane x;
    memcpy(&x, src, sizeof x);
    return x;
}

static inline void store(int32_t *dst, lane x)
{
    memcpy(dst, &x, sizeof x);
}

typedef struct { lane x[4]; } points;
typedef struct { lane x[2]; } pair;

/* B^T and 2G in the evaluation order 0, 1, -1, infinity. */
static inline points data_map(lane a, lane b, lane c, lane d)
{
    return (points){{sub(c, a), add(b, c), sub(c, b), sub(d, b)}};
}

static inline points filter_map(lane a, lane b, lane c)
{
    const lane zero = {0};
    const lane sum = add(a, c);
    return (points){{sub(zero, add(a, a)), add(sum, b), sub(sum, b), add(c, c)}};
}

static inline points data_row(const int32_t *d, size_t n)
{
    return data_map(load(d), load(d + n), load(d + 2*n), load(d + 3*n));
}

static inline points filter_row(const int32_t *g, size_t n)
{
    return filter_map(load(g), load(g + n), load(g + 2*n));
}

static inline points hadamard(points d, points g)
{
    points p;
    for (size_t j = 0; j < 4; ++j) {
        p.x[j] = mul(d.x[j], g.x[j]);
    }
    return p;
}

/* A^T applied to the four products. Retain the factor of two per
 * dimension until the full tile has been reconstructed. */
static inline pair inverse(lane p, lane q, lane r, lane s)
{
    return (pair){{add(p, add(q, r)), add(sub(q, r), s)}};
}

static inline pair reduce_points(points p)
{
    return inverse(p.x[0], p.x[1], p.x[2], p.x[3]);
}

void KERNEL(win1)(size_t n, const int32_t *d, const int32_t *g, int32_t *restrict out)
{
    for (size_t i = 0; i < n; i += LANES) {
        const points p = hadamard(data_row(d + i, n), filter_row(g + i, n));
        const pair y = reduce_points(p);
        store(out + i, unscale(y.x[0], 1));
        store(out + n + i, unscale(y.x[1], 1));
    }
}

void KERNEL(win2)(size_t n, const int32_t *d, const int32_t *g, int32_t *restrict out)
{
    for (size_t i = 0; i < n; i += LANES) {
        points rows[4], filters[3];
        pair columns[4];
        for (size_t j = 0; j < 4; ++j) {
            rows[j] = data_row(d + 4*j*n + i, n);
        }
        for (size_t j = 0; j < 3; ++j) {
            filters[j] = filter_row(g + 3*j*n + i, n);
        }
        for (size_t k = 0; k < 4; ++k) {
            const points v = data_map(rows[0].x[k], rows[1].x[k],
                                      rows[2].x[k], rows[3].x[k]);
            const points w = filter_map(filters[0].x[k], filters[1].x[k],
                                        filters[2].x[k]);
            columns[k] = reduce_points(hadamard(v, w));
        }
        for (size_t j = 0; j < 2; ++j) {
            const pair y = inverse(columns[0].x[j], columns[1].x[j],
                                   columns[2].x[j], columns[3].x[j]);
            store(out + (2*j)*n + i, unscale(y.x[0], 2));
            store(out + (2*j+1)*n + i, unscale(y.x[1], 2));
        }
    }
}

typedef struct { lane a, b, c, d; } block;

static inline block load_block(const int32_t *p, size_t n)
{
    return (block){load(p), load(p + n), load(p + 4*n), load(p + 5*n)};
}

static inline void store_block(int32_t *p, size_t n, block x)
{
    store(p, x.a);
    store(p + n, x.b);
    store(p + 4*n, x.c);
    store(p + 5*n, x.d);
}

static inline block plus(block x, block y)
{
    return (block){add(x.a, y.a), add(x.b, y.b), add(x.c, y.c), add(x.d, y.d)};
}

static inline block minus(block x, block y)
{
    return (block){sub(x.a, y.a), sub(x.b, y.b), sub(x.c, y.c), sub(x.d, y.d)};
}

static inline block product(block x, block y)
{
    return (block){
        add(mul(x.a, y.a), mul(x.b, y.c)),
        add(mul(x.a, y.b), mul(x.b, y.d)),
        add(mul(x.c, y.a), mul(x.d, y.c)),
        add(mul(x.c, y.b), mul(x.d, y.d))
    };
}

void KERNEL(strassen)(size_t n, const int32_t *a, const int32_t *b, int32_t *restrict out)
{
    for (size_t i = 0; i < n; i += LANES) {
        const block a11 = load_block(a + i, n);
        const block a12 = load_block(a + 2*n + i, n);
        const block a21 = load_block(a + 8*n + i, n);
        const block a22 = load_block(a + 10*n + i, n);
        const block b11 = load_block(b + i, n);
        const block b12 = load_block(b + 2*n + i, n);
        const block b21 = load_block(b + 8*n + i, n);
        const block b22 = load_block(b + 10*n + i, n);

        const block m1 = product(plus(a11, a22), plus(b11, b22));
        const block m2 = product(plus(a21, a22), b11);
        const block m3 = product(a11, minus(b12, b22));
        const block m4 = product(a22, minus(b21, b11));
        const block m5 = product(plus(a11, a12), b22);
        const block m6 = product(minus(a21, a11), plus(b11, b12));
        const block m7 = product(minus(a12, a22), plus(b21, b22));

        store_block(out + i, n, plus(minus(plus(m1, m4), m5), m7));
        store_block(out + 2*n + i, n, plus(m3, m5));
        store_block(out + 8*n + i, n, plus(m2, m4));
        store_block(out + 10*n + i, n, plus(plus(minus(m1, m2), m3), m6));
    }
}
