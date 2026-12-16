#ifndef CERT_KERNELS_H
#define CERT_KERNELS_H

#include <stddef.h>
#include <stdint.h>

enum cert_isa { CERT_SCALAR, CERT_AVX2, CERT_AVX512F, CERT_AUTO };
enum cert_status { CERT_OK, CERT_UNSUPPORTED, CERT_INVALID, CERT_RANGE, CERT_NOMEM };

int cert_supported(int isa);

/* All values are signed Q10. Round once, to nearest with ties away from zero.
 * Supply nonoverlapping buffers of the indicated positive length in elements.
 * Every checked error leaves all outputs untouched. All bounds below
 * refer to encoded integer units, where 1024 represents one. */

/* Spectral inputs have magnitude at most 32768. */
int cert_spectral(int isa, size_t n, const int32_t *x, int32_t *out);

/* Row-major matrices with both dimensions <= 256 and entries in [-2048, 2048]. */
int cert_matrix(int isa, size_t rows, size_t cols, const int32_t *x, int32_t *out);

/* Use the sign of the exact interpolant, including sign(0) = 0.
 * Require |w|, |m|, |g| <= 2^20, 0 <= eta <= 2^20 and b1, b2 in [0, 1024].
 * Set b1 = b2 = 0 for SignSGD. There is no weight decay. */
int cert_lion(int isa, size_t n, const int32_t *w, const int32_t *m, const int32_t *g,
              int32_t eta, int32_t b1, int32_t b2, int32_t *new_w, int32_t *new_m);

#endif
