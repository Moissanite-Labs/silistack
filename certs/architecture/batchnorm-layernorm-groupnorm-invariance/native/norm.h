#ifndef NORM_H
#define NORM_H

#include <stddef.h>
#include <stdint.h>

enum family { LAYER, GROUP, BATCH, RMS };
enum { MAX_N = 1024, MAX_VALUE = 32767, MAX_GAIN = 4 };

/* For a block of length n the denominators, in field order, are
   n, n, n^2 (n-1), n^2 (n-1). The second field gives mean square. */
struct moments {
    int64_t sum, energy, population, corrected;
};

struct evidence {
    struct moments input, image;
    int32_t residual[2][MAX_N];  /* n x_i - sum, for the two blocks */
};

/* Each call verifies one reduction block and its proposed affine image.
   A result of zero means failure. Only the first n residuals are defined
   on success. The input blocks and output must be disjoint. */
typedef int kernel(enum family, size_t n, int gain, int shift,
                   const int32_t *x, const int32_t *y, struct evidence *out);

extern kernel scalar, avx2, avx512f;

#endif
