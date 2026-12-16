#include "rollout.h"

/* Compiled for the baseline ISA. The CPU probe includes OS register support. */
int supported(void)
{
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f");
}

int valid(size_t n, size_t steps, int32_t p, int32_t q, int32_t scale,
          int32_t eps, int32_t cap, const int32_t *delta, const int32_t *ratio)
{
    if (!n || !steps || n > SIZE_MAX / sizeof(int32_t) / steps ||
        !delta || !ratio || p < 0 || q < 1 || p > q || eps < 0 ||
        scale <= eps || scale > INT32_MAX - eps || cap <= scale)
        return 0;

    /* For k = steps - 1 - t, the numerator is
     *     B[t] = q^k delta[t] + p B[t+1].
     * Bound both summands before cancellation. The sum of two products
     * of non-negative 31-bit factors fits in int64_t. Bound every PPO
     * product too, including those later discarded by lane selection. */
    int64_t power = 1;
    int64_t bound = 0;
    for (size_t t = steps; t-- > 0;) {
        int32_t factor = cap > scale + eps ? cap : scale + eps;
        int32_t peak = 0;
        for (size_t i = t*n; i < (t+1)*n; ++i) {
            if (delta[i] == INT32_MIN || ratio[i] < 0)
                return 0;
            const int32_t mag = delta[i] < 0 ? -delta[i] : delta[i];
            if (mag > peak)
                peak = mag;
            if (ratio[i] > factor)
                factor = ratio[i];
        }
        bound = power * peak + p * bound;
        if (bound > INT32_MAX || factor * bound > INT32_MAX)
            return 0;
        if (t && (power *= q) > INT32_MAX)
            return 0;
    }
    return 1;
}
