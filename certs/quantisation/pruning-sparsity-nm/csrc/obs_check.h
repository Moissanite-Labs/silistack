#ifndef OBS_CHECK_H
#define OBS_CHECK_H

#include <stddef.h>
#include <stdint.h>

/*
 * Exact verifier for a square calibration matrix of order 1..8.
 * Supply n*n row-major entries of X and n entries each of w and delta.
 * A set bit j in pruned forces w[j] + delta[j] = 0.
 *
 * Clear denominators by scaling X by s and both vectors by t. Supply
 * loss, naive loss and gap multiplied by 2*(s*t)^2 as integer energies.
 * Magnitudes may reach 8192 in either vector and 100 in X (50 at n=8).
 * Return 1 for a certified fixed-mask minimum and 0 on any failure.
 */
int obs_check(size_t n, uint32_t pruned, const int64_t *x, const int64_t *w,
              const int64_t *delta, int64_t energy, int64_t naive, int64_t gap);

#endif
