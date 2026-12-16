#ifndef FAST_KERNELS_H
#define FAST_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Each component occupies n consecutive samples. Flatten the components
 * of a tile or matrix in row-major order. n must be a multiple of 16.
 * Inputs are integers from -127 to 127. Outputs must be disjoint from
 * the inputs. Buffers need only the ordinary alignment of int32_t.
 *
 * win1       4 samples and 3 coefficients -> 2 outputs per instance
 * win2       4x4 tile and 3x3 filter      -> 2x2 tile
 * strassen   4x4 matrix and 4x4 matrix    -> 4x4 matrix
 */
typedef void batch_kernel(size_t n, const int32_t *a, const int32_t *b, int32_t *out);

batch_kernel win1_scalar;
batch_kernel win1_avx2;
batch_kernel win1_avx512;
batch_kernel win2_scalar;
batch_kernel win2_avx2;
batch_kernel win2_avx512;
batch_kernel strassen_scalar;
batch_kernel strassen_avx2;
batch_kernel strassen_avx512;

#endif
