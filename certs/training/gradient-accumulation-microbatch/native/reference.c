#include "engine.h"

#include <string.h>

/* Reconstruct membership first, without trusting the advertised counts.
 * No kernel runs until all length and range checks have passed. */
static int validate(const Batch *b, int *owner)
{
    if (b->m < 1 || b->m > MAX_M || b->total < 1 || b->total > MAX_N ||
        b->width < 1 || b->width > LANES)
        return 0;
    for (int t = 0; t < b->total; ++t)
        owner[t] = -1;
    for (int a = 0; a < b->m; ++a) {
        int active = 0;
        for (int i = 0; i < SLOTS; ++i) {
            const int t = b->index[a][i];
            if (t == IGNORE)
                continue;
            if (t < 0 || t >= b->total || owner[t] != -1)
                return 0;
            owner[t] = a;
            ++active;
        }
        if (!active || active != b->count[a] || SCALE % active != 0)
            return 0;
    }
    for (int t = 0; t < b->total; ++t) {
        if (owner[t] < 0)
            return 0;
        for (int j = 0; j < DIM; ++j) {
            for (int i = 0; i < b->width; ++i) {
                int64_t x = b->x[t][j][i];
                if (x < -LIMIT || x > LIMIT)
                    return 0;
            }
        }
    }
    return 1;
}

/* Work in original token order. Use per-token weights for bias, pairwise
 * distances for row variances, centered deviations for column variances. */
int reference(const Batch *b, Result *r)
{
    int owner[MAX_N];
    if (!validate(b, owner))
        return 0;
    memset(r, 0, sizeof *r);
    const int n = b->total;
    for (int i = 0; i < b->width; ++i) {
        int64_t block[MAX_M][DIM] = {{0}};
        int64_t scaled[DIM] = {0};
        for (int t = 0; t < n; ++t) {
            const int a = owner[t];
            const int length = b->count[a];
            int64_t row_sum = 0;
            for (int j = 0; j < DIM; ++j) {
                const int64_t x = b->x[t][j][i];
                row_sum += x;
                const int64_t share = x * (SCALE / length);
                block[a][j] += x;
                r->sum[j][i] += x;
                scaled[j] += share;
                r->bias[j][i] += (n - b->m * length) * share;
                for (int k = 0; k < j; ++k) {
                    const int64_t d = x - b->x[t][k][i];
                    r->row[t][i] += d * d;
                }
            }
            /* Sum of squares via the pairwise row distances. */
            const int64_t second = r->row[t][i] + row_sum * row_sum;
            if (second % DIM)
                return 0;
            r->rms[t][i] = second / DIM;
            for (int g = 0; g < DIM / 2; ++g) {
                const int64_t x = b->x[t][2 * g][i];
                const int64_t y = b->x[t][2 * g + 1][i];
                r->group[t][g][i] = 2 * (x * x + y * y) - (x + y) * (x + y);
            }
        }
        for (int j = 0; j < DIM; ++j) {
            const int64_t s = r->sum[j][i];
            r->weighted[j][i] = s * SCALE;
            r->pairs[j][i] = r->bias[j][i];
            r->dot[i] += s * scaled[j];

            int64_t global = 0, local[MAX_M] = {0};
            for (int t = 0; t < n; ++t) {
                const int a = owner[t];
                const int64_t x = b->x[t][j][i];
                const int64_t d = n * x - s;
                const int64_t e = b->count[a] * x - block[a][j];
                global += d * d;
                local[a] += e * e;
            }
            for (int a = 0; a < b->m; ++a) {
                const int length = b->count[a];
                if (global % n || local[a] % length)
                    return 0;
                r->delta[a][j][i] = n * n * (local[a] / length)
                                   - length * length * (global / n);
            }
        }
        r->reversed[i] = r->dot[i] < 0;
    }
    return 1;
}
