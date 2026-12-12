#include "obs_check.h"

/*
 * Expand along the first remaining row. With |X_ij| <= B, every product
 * and partial sum is bounded by n! B^n. Both 7! 100^7 and 8! 50^8 fit.
 */
static int64_t determinant(size_t n, const int64_t *row, uint32_t columns)
{
    if (columns == 0) return 1;
    int64_t sum = 0, sign = 1;
    for (size_t j = 0; j < n; ++j) {
        uint32_t bit = 1u << j;
        if (!(columns & bit)) continue;
        if (row[j] != 0) {
            sum += sign * row[j] * determinant(n, row + n, columns ^ bit);
        }
        sign = -sign;
    }
    return sum;
}

int obs_check(size_t n, uint32_t pruned, const int64_t *x, const int64_t *w,
              const int64_t *delta, int64_t energy, int64_t naive, int64_t gap)
{
    if (!n || n > 8 || !x || !w || !delta || pruned >= (1u << n)) return 0;
    int64_t limit = n == 8 ? 50 : 100;
    for (size_t i = 0; i < n * n; ++i) {
        if (x[i] < -limit || x[i] > limit) return 0;
    }
    for (size_t j = 0; j < n; ++j) {
        if (w[j] < -8192 || w[j] > 8192 || delta[j] < -8192 || delta[j] > 8192) return 0;
        if ((pruned & (1u << j)) && delta[j] != -w[j]) return 0;
    }

    /* det(X) != 0 implies X^T X is positive definite. */
    if (!determinant(n, x, (1u << n) - 1u)) return 0;

    /* |residual| <= R = 8*100*8192. Energies <= 8 R^2, |gradient| <= 800 R. */
    int64_t gradient[8] = {0}, best = 0, base = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t *row = x + i * n;
        int64_t residual = 0, direct = 0;
        for (size_t j = 0; j < n; ++j) {
            residual += row[j] * delta[j];
            if (pruned & (1u << j)) direct -= row[j] * w[j];
        }
        best += residual * residual;
        base += direct * direct;
        for (size_t j = 0; j < n; ++j) gradient[j] += row[j] * residual;
    }
    for (size_t j = 0; j < n; ++j) {
        if (!(pruned & (1u << j)) && gradient[j] != 0) return 0;
    }
    return best == energy && base == naive && base - best == gap;
}
