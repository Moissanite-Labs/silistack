#ifndef NORM_H
#define NORM_H

#include <stddef.h>
#include <stdint.h>

enum ns_isa { NS_SCALAR, NS_AVX2, NS_AVX512F, NS_AUTO };
enum ns_status {
    NS_OK = 0, NS_INVALID = -1, NS_RANGE = -2, NS_UNSUPPORTED = -3,
    NS_INEXACT = -4, NS_MISMATCH = -5
};
enum { NS_LIMIT = 32768, NS_EPS_LIMIT = 65535, NS_FIELDS = 5 };

/* Returns 1 for usable selectors (including AUTO) and 0 otherwise. */
int ns_supported(int isa);

/*
 * All arrays are contiguous, row-major and caller-owned. Provide the full
 * extents below. Outputs must be disjoint from all other buffers. Discard
 * outputs on any nonzero status. Each dimension is in [1, NS_LIMIT].
 * Every int32_t element (including prepared outputs) has magnitude <= NS_LIMIT.
 *
 * out[batch][5] holds sum(x), sum(x^2), sum(z), sum(z^2), and the numerator
 * of population variance over dim^2, with z[i] = x[i] - x[0] for each row.
 */
int ns_stats(int isa, const int32_t *x, size_t batch, size_t dim, int64_t *out);

/* Verify rms_num / rms_den = sqrt(mean(x^2) + eps_num / eps_den).
 * Both epsilon terms are bounded by NS_EPS_LIMIT. Denominators and the
 * claimed RMS must be positive. Fractions need not be in lowest terms.
 */
int ns_rms(int isa, const int32_t *x, size_t dim,
           uint32_t eps_num, uint32_t eps_den, uint32_t rms_num, uint32_t rms_den);

/* Prepare xm = x / s, wm = w * gamma * s channelwise. s[dim] is positive.
 * Supply all ones in gamma[dim] or s[dim] to skip that transformation.
 * A nonintegral xm element returns NS_INEXACT. Matrices follow ns_project.
 */
int ns_prepare(const int32_t *x, const int32_t *w, const int32_t *gamma,
               const int32_t *s, size_t batch, size_t dim, size_t outputs,
               int32_t *xm, int32_t *wm);

/* x[batch][dim] times transpose(w[outputs][dim]) -> out[batch][outputs]. */
int ns_project(int isa, const int32_t *x, const int32_t *w,
               size_t batch, size_t dim, size_t outputs, int64_t *out);

#endif
