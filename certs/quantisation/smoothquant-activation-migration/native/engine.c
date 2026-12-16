#include "engine.h"

#include <stdlib.h>

/*
 * Only internally generated and bounded fixtures enter these kernels. Every
 * multiply has signed 32-bit factors and a full 64-bit result. The independent
 * checker bounds the operands before dispatch, including perturbed scales.
 */
static int64_t larger(int64_t x, int64_t y)
{
    return x > y ? x : y;
}

static void gauge_range(const GaugeInput *in, Gauge *out, size_t i, size_t n)
{
    for (; i < n; ++i) {
        int64_t raw[4] = {0}, scaled[4] = {0};
        for (size_t j = 0; j < D; ++j) {
            const Channel *c = &in->data[j];
            int64_t x[2], w[2];
            for (size_t r = 0; r < 2; ++r) {
                x[r] = c->x[r][i] * in->left[j][i];
                w[r] = c->w[r][i] * in->right[j][i];
            }
            for (size_t r = 0; r < 2; ++r) {
                for (size_t k = 0; k < 2; ++k) {
                    raw[2*r+k] += c->x[r][i] * c->w[k][i];
                    scaled[2*r+k] += x[r] * w[k];
                }
            }
            int64_t a = larger(llabs(c->x[0][i]), llabs(c->x[1][i]));
            int64_t b = larger(llabs(c->w[0][i]), llabs(c->w[1][i]));
            int64_t u = larger(llabs(x[0]), llabs(x[1]));
            int64_t v = larger(llabs(w[0]), llabs(w[1]));
            out->product[j][i] = a * b;
            out->moved[j][i] = u * v;
            out->worst[j][i] = larger(u, v);
        }
        for (size_t k = 0; k < 4; ++k) {
            out->dot[k][i] = raw[k];
            out->migrated[k][i] = scaled[k];
        }
    }
}

static void gauge_scalar(const GaugeInput *in, Gauge *out, size_t n)
{
    gauge_range(in, out, 0, n);
}

/* A tie for a power-of-two peak forces |value| = peak/2, i.e. 63.5. */
static int64_t nearest(int64_t value, int64_t peak)
{
    int64_t code = (llabs(value) * LEVELS + peak / 2) / peak;
    return value < 0 ? -code : code;
}

static void quant_range(const Channel *in, Errors *out, size_t i, size_t n)
{
    for (; i < n; ++i) {
        int64_t exact[4] = {0};
        int64_t q[3][4] = {{0}}, lost_x[3] = {0}, lost_w[3] = {0};
        for (size_t j = 0; j < D; ++j) {
            const Channel *c = &in[j];
            for (size_t r = 0; r < 2; ++r)
                for (size_t k = 0; k < 2; ++k)
                    exact[2*r+k] += c->x[r][i] * c->w[k][i];
            for (size_t h = 0; h < 3; ++h) {
                int64_t s = j == 0 ? INT64_C(1) << (4*h) : 1;
                int64_t x[2], w[2];
                for (size_t r = 0; r < 2; ++r) {
                    x[r] = nearest(c->x[r][i], (4096 >> (4*h)) * s);
                    w[r] = nearest(c->w[r][i] * s, 16 << (4*h));
                    lost_x[h] += j != 0 && x[r] == 0;
                    lost_w[h] += j != 0 && w[r] == 0;
                }
                for (size_t r = 0; r < 2; ++r)
                    for (size_t k = 0; k < 2; ++k)
                        q[h][2*r+k] += x[r] * w[k];
            }
        }
        for (size_t h = 0; h < 3; ++h) {
            Quantized *z = &out->at[h];
            z->lost_x[i] = lost_x[h];
            z->lost_w[i] = lost_w[h];
            for (size_t k = 0; k < 4; ++k) {
                int64_t diff = PEAK * q[h][k] - LEVELS * LEVELS * exact[k];
                z->dot[k][i] = q[h][k];
                z->squared[k][i] = diff * diff;
            }
        }
    }
}

static void quant_scalar(const Channel *in, Errors *out, size_t n)
{
    quant_range(in, out, 0, n);
}

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define HAVE_TARGETS
#include <immintrin.h>
#define LANES 4
#include "vectors.inc"
#undef LANES
#define LANES 8
#include "vectors.inc"
#undef LANES
#endif

size_t engines(Engine available[3])
{
    size_t n = 0;
    available[n++] = (Engine){"scalar", gauge_scalar, quant_scalar};
#ifdef HAVE_TARGETS
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        available[n++] = (Engine){"avx2", gauge_avx2, quant_avx2};
    if (__builtin_cpu_supports("avx512f"))
        available[n++] = (Engine){"avx512f", gauge_avx512f, quant_avx512f};
#endif
    return n;
}
