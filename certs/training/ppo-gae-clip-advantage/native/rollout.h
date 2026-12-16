#ifndef ROLLOUT_H
#define ROLLOUT_H

#include <stddef.h>
#include <stdint.h>

/*
 * All buffers are disjoint, contiguous, time-major int32_t arrays of
 * n * steps elements. Entry t*n+i refers to trajectory i at time t.
 * Call supported() for the SIMD paths and valid() before using the kernels.
 * Pass the same inputs throughout, in particular the advantage from gae.
 */
int supported(void);
int valid(size_t n, size_t steps, int32_t p, int32_t q, int32_t scale,
          int32_t eps, int32_t cap, const int32_t *delta, const int32_t *ratio);

/* delta is in common units. With p/q = gamma * lambda, adv[t] is in
 * units of delta / q^(steps - 1 - t). The terminal continuation is zero. */
typedef void gae_fn(size_t n, size_t steps, int32_t p, int32_t q,
                    const int32_t *delta, int32_t *adv);

/* count = n * steps. ratio, eps and cap have denominator scale. Both
 * objectives have the additional denominator of the corresponding adv.
 * Masks for ordinary PPO are 0 or 1. outside counts either excursion,
 * clipped counts only a strict reduction in the surrogate, active marks
 * non-zero derivatives. At a kink neither clipped nor active is set. */
typedef void ppo_fn(size_t count, int32_t scale, int32_t eps, int32_t cap,
                    const int32_t *ratio, const int32_t *adv,
                    int32_t *clip, int32_t *dual, int32_t *outside,
                    int32_t *clipped, int32_t *active);

gae_fn gae_scalar, gae_avx2, gae_avx512;
ppo_fn ppo_scalar, ppo_avx2, ppo_avx512;

#endif
