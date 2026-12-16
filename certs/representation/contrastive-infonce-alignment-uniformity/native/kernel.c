#include "kernel.h"
#ifdef SIMD
#include "lanes.h"
#endif

static int32_t dot(const int32_t *x, const int32_t *y, int d)
{
    int a = 0;
    int32_t total = 0;
#ifdef SIMD
    vector partial = broadcast(0);
    for (; a + WIDTH <= d; a += WIDTH)
        partial = add(partial, multiply(load(x + a), load(y + a)));
    total = sum(partial);
#endif
    for (; a < d; ++a)
        total += x[a] * y[a];
    return total;
}

void KERNEL(const batch *b, result *out)
{
    const int k = b->k, d = b->d;
    const int32_t norm = b->q * b->q;
    int32_t positive[MAX_K], hardest[MAX_K];
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j <= i; ++j) {
            const int32_t g = dot(b->u + i*d, b->u + j*d, d);
            out->gram[i*k + j] = g;
            out->gram[j*k + i] = g;
        }
    }

    out->potential = 0;
    out->off_diagonal = -(int64_t)k * norm;
    for (int i = 0; i < k; ++i) {
        int32_t *row = out->gram + i*k;
        int j = 0;
#ifdef SIMD
        vector rowsum = broadcast(0), energy = broadcast(0);
        for (; j + WIDTH <= k; j += WIDTH) {
            vector g = load(row + j);
            rowsum = add(rowsum, g);
            energy = wide_add(energy, squares(g));
        }
        out->off_diagonal += sum(rowsum);
        out->potential += wide_sum(energy);
#endif
        for (; j < k; ++j) {
            out->off_diagonal += row[j];
            out->potential += (int64_t)row[j] * row[j];
        }

        /* Exclude self and the paired view from the maximum. Every
         * possible negative is at least -norm by Cauchy-Schwarz. */
        const int32_t self = row[i];
        positive[i] = row[i ^ 1];
        row[i] = row[i ^ 1] = -norm;
        int32_t best = -norm;
        j = 0;
#ifdef SIMD
        vector maxima = broadcast(-norm);
        for (; j + WIDTH <= k; j += WIDTH)
            maxima = maximum(maxima, load(row + j));
        best = largest(maxima);
#endif
        for (; j < k; ++j)
            if (row[j] > best)
                best = row[j];
        hardest[i] = best;
        row[i] = self;
        row[i ^ 1] = positive[i];
    }

    /* Use both directions of each positive pair. */
    int i = 0;
    out->alignment = 0;
#ifdef SIMD
    vector separation = broadcast(0);
    for (; i + WIDTH <= k; i += WIDTH) {
        vector pos = load(positive + i);
        store(out->margin + i, subtract(pos, load(hardest + i)));
        separation = add(separation, subtract(broadcast(norm), pos));
    }
    out->alignment = 2 * sum(separation);
#endif
    for (; i < k; ++i) {
        out->margin[i] = positive[i] - hardest[i];
        out->alignment += 2 * (norm - positive[i]);
    }
}
