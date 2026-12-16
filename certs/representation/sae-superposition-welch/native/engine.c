#include "engine.h"

#include <stdlib.h>

/*
 * |G|, c <= 2^11, x <= 2^15 in magnitude, p <= 2^17, |cx-Wp| <= 2^26
 * since 0 <= cz-p <= 2^17. |dual| <= 2^34, d sum Gij^2 <= 2^39.
 * Vector multipliers read signed low 32 bits and widen to 64. We never
 * multiply an accumulated sum of squares or a dual component this way.
 */
int valid(const Batch *a)
{
    if (a->d < 1 || a->d > MAX_D || a->m <= a->d || a->m > MAX_M)
        return 0;
    for (int l = 0; l < LANES; ++l) {
        if (a->c[l] <= 0 || a->lam[l] < 1 || a->lam[l] > 131072 ||
            a->tau[l] < 0 || a->tau[l] > 16777216)
            return 0;
        for (int i = 0; i < a->m; ++i) {
            if (a->z[i][l] < 0 || a->z[i][l] > 64)
                return 0;
            int64_t norm = 0;
            for (int r = 0; r < a->d; ++r) {
                int64_t v = a->w[i][r][l];
                if (v < -8 || v > 8)
                    return 0;
                norm += v * v;
            }
            if (norm != a->c[l])
                return 0;
        }
    }
    return 1;
}

static void scalar_gram(const Batch *a, Bounds *b)
{
    int d = a->d, m = a->m;
    for (int l = 0; l < LANES; ++l) {
        int64_t sum = 0, peak = 0, c = a->c[l];
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= i; ++j) {
                int64_t dot = 0;
                for (int r = 0; r < d; ++r)
                    dot += a->w[i][r][l] * a->w[j][r][l];
                b->gram[i][j][l] = dot;
                if (i != j) {
                    b->gram[j][i][l] = dot;
                    sum += 2 * dot * dot;
                    if (llabs(dot) > peak)
                        peak = llabs(dot);
                }
            }
        }
        b->slack[l] = d * sum - m * (m - d) * c * c;
        b->peak[l] = peak;
        b->welch[l] = b->slack[l] >= 0 && d * (m - 1) * peak * peak >= (m - d) * c * c;
    }
}

static void scalar_encode(const Batch *a, Encoding *e)
{
    for (int l = 0; l < LANES; ++l) {
        int64_t y[MAX_D], c = a->c[l], lam = a->lam[l], bound = c * lam;
        for (int i = 0; i < a->m; ++i) {
            int64_t p = c * a->z[i][l] - lam;
            e->p[i][l] = p > 0 ? p : 0;
        }
        for (int r = 0; r < a->d; ++r) {
            int64_t x = 0, fit = 0;
            for (int i = 0; i < a->m; ++i) {
                x += a->w[i][r][l] * a->z[i][l];
                fit += a->w[i][r][l] * e->p[i][l];
            }
            e->x[r][l] = x;
            y[r] = c * x - fit;
        }
        int support = 1, kkt = 1;
        for (int i = 0; i < a->m; ++i) {
            int64_t corr = 0, dual = 0;
            for (int r = 0; r < a->d; ++r) {
                corr += a->w[i][r][l] * e->x[r][l];
                dual += a->w[i][r][l] * y[r];
            }
            e->corr[i][l] = corr;
            e->jump[i][l] = corr > a->tau[l];
            e->dual[i][l] = dual;
            support &= e->jump[i][l] == (a->z[i][l] > 0);
            kkt &= e->p[i][l] > 0 ? dual == bound : llabs(dual) <= bound;
        }
        e->recovered[l] = support;
        e->kkt[l] = kkt;
    }
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

#define WIDTH 4
#include "vector.inc"
#undef WIDTH
#define WIDTH 8
#include "vector.inc"
#undef WIDTH
#endif

size_t engines(Engine out[MAX_ENGINES])
{
    size_t n = 0;
    out[n++] = (Engine){"scalar", scalar_gram, scalar_encode};
#if defined(__x86_64__) || defined(__i386__)
    /* Feature queries include OS support for the corresponding register state. */
    if (__builtin_cpu_supports("avx2"))
        out[n++] = (Engine){"avx2", gram4, encode4};
    if (__builtin_cpu_supports("avx512f"))
        out[n++] = (Engine){"avx512f", gram8, encode8};
#endif
    return n;
}
