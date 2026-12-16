#include "engine.h"
#include <stdlib.h>

static int rtne(int w, int peak)
{
    if (!peak)
        return 0;
    const int n = abs(7 * w);
    int q = n / peak;
    const int rem = n % peak;
    if (2 * rem > peak || (2 * rem == peak && q % 2 != 0))
        ++q;
    return w < 0 ? -q : q;
}

void quant_scalar(const QuantInput *in, QuantResult *out, size_t first)
{
    for (size_t i = first; i < N; ++i) {
        int w[G], x[G], peak = 0;
        int dot = 0, scaled = 0, hat7 = 0;
        for (int j = 0; j < G; ++j) {
            const int s = 1 << in->e[j][i];
            w[j] = in->w[j][i] * s;
            x[j] = in->x[j][i] / s;
            if (abs(w[j]) > peak)
                peak = abs(w[j]);
            dot += in->w[j][i] * in->x[j][i];
            scaled += w[j] * x[j];
        }
        for (int j = 0; j < G; ++j) {
            const int q = rtne(w[j], peak);
            out->q[j][i] = q;
            hat7 += peak * q * x[j];
        }
        const int err = 7 * dot - hat7;
        out->peak[i] = peak;
        out->dot[i] = dot;
        out->scaled[i] = scaled;
        out->hat7[i] = hat7;
        out->err49[i] = err * err;
    }
}

static int64_t larger(int64_t a, int64_t b)
{
    return a > b ? a : b;
}

void sweep_scalar(const SweepInput *in, SweepResult *out, size_t first)
{
    for (size_t i = first; i < N; ++i) {
        const int64_t u = in->v[0][i];
        int64_t left = u, right = 0, m = 0;
        for (int j = 1; j < G; ++j) {
            const int64_t v = in->v[j][i];
            if (j < G / 2)
                left = larger(left, v);
            else
                right = larger(right, v);
            m = larger(m, v);
        }
        const int64_t p = in->p[i], r = in->r[i], a = in->a[i], b = in->b[i];
        const int64_t parent = larger(u, m), top = larger(m * r, u * p);
        /* Clear 12 * 7^2 * (p*r)^2 on both sides of the proxy inequality. */
        const int64_t best = (u * u * a + parent * parent * b) * p * p * r * r;
        const int64_t trial = top * top * (a * r * r + b * p * p);
        out->left[i] = left;
        out->right[i] = right;
        out->parent[i] = parent;
        out->best[i] = best;
        out->trial[i] = trial;
        out->failed[i] = left > parent || right > parent || best > trial;
    }
}
