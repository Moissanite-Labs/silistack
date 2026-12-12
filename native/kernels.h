#ifndef KERNELS_H
#define KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* w[0..n) holds descending unsigned masses with 0 < sum(w) <= UINT32_MAX.
 * Trailing zeros are allowed. Only mass also accepts an empty or zero prefix.
 * The caller checks the bounds and instruction set before dispatch. */
struct kernels {
    const char *name;
    /* Least prefix length with mass >= target, 1 <= target <= sum(w). */
    size_t (*nucleus)(const uint32_t *w, size_t n, uint32_t target);
    /* Count w[i] >= w[0] * num / den in rationals, 0 < num <= den. */
    size_t (*min_p)(const uint32_t *w, size_t n, uint32_t num, uint32_t den);
    /* Numerator of retained probability for a prefix of length n. */
    uint32_t (*mass)(const uint32_t *w, size_t n);
    /* Zero-based inverse CDF for the grid draw / sum(w), draw < sum(w). */
    size_t (*sample)(const uint32_t *w, size_t n, uint32_t draw);
};

extern const struct kernels scalar, avx2, avx512;

#endif
