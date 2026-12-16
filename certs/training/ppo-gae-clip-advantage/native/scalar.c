#include "rollout.h"

void gae_scalar(size_t n, size_t steps, int32_t p, int32_t q,
                const int32_t *delta, int32_t *adv)
{
    int32_t power = 1;
    for (size_t t = steps; t-- > 0;) {
        for (size_t i = t*n; i < (t+1)*n; ++i) {
            const int32_t next = t+1 == steps ? 0 : adv[i+n];
            adv[i] = power * delta[i] + p * next;
        }
        if (t)
            power *= q;
    }
}

void ppo_scalar(size_t count, int32_t scale, int32_t eps, int32_t cap,
                const int32_t *ratio, const int32_t *adv, int32_t *clip,
                int32_t *dual, int32_t *outside, int32_t *clipped, int32_t *active)
{
    const int32_t lo = scale - eps, hi = scale + eps;
    for (size_t i = 0; i < count; ++i) {
        const int32_t a = adv[i], r = ratio[i];
        const int32_t limited = r < lo ? lo : r > hi ? hi : r;
        const int32_t raw = r * a, bounded = limited * a;
        const int32_t value = raw < bounded ? raw : bounded;
        clip[i] = value;
        dual[i] = a < 0 && value < cap * a ? cap * a : value;
        outside[i] = r < lo || r > hi;
        clipped[i] = raw > bounded;
        active[i] = (a > 0 && r < hi) || (a < 0 && r > lo);
    }
}
