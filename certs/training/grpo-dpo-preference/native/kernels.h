#ifndef PREFERENCE_KERNELS_H
#define PREFERENCE_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* Validate each batch before invoking a kernel. All buffers must be
   non-overlapping, with groups * g elements for center and n for ppo.
   Both counts must be positive. Group size runs from 2 through 1024.
   Rewards and advantages must fit signed 32 bits. Ratios must be in
   [1, INT32_MAX], with 0 < eps < unit and unit + eps <= INT32_MAX.
   Sums, products and outputs use signed 64 bits. */
int valid_center(const int64_t *rewards, size_t groups, size_t g);
int valid_ppo(const int64_t *ratio, const int64_t *adv, size_t n,
              int64_t unit, int64_t eps);

typedef struct {
    const char *name;
    /* Contiguous groups of size g. Output is g times centered reward. */
    void (*center)(const int64_t *rewards, int64_t *out, size_t groups, size_t g);
    /* Ratio and radius have denominator unit. Output has the scale of
       unit * adv. Mask is 1 only if clipping strictly decreases the objective. */
    void (*ppo)(const int64_t *ratio, const int64_t *adv, int64_t *out,
                int64_t *mask, size_t n, int64_t unit, int64_t eps);
} Kernel;

/* Returns the number of entries filled, scalar first, widest supported last. */
size_t available_kernels(Kernel result[3]);

#endif
