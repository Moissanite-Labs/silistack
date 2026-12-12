#include "obs_check.h"

#include <stdio.h>

int main(void)
{
    const int64_t x[] = {1, 1, 1, 0}, singular[] = {1, 1, 2, 2};
    const int64_t w[] = {2, 3}, d[] = {-2, 2}, wrong[] = {-2, -2};
    const int64_t bad[] = {INT64_MIN, 2};
    if (!obs_check(2, 1, x, w, d, 4, 8, 4) ||
        obs_check(2, 1, x, w, wrong, 20, 8, -12) ||
        obs_check(2, 1, singular, w, d, 0, 20, 20) ||
        obs_check(2, 1, x, w, d, 5, 8, 3) ||
        obs_check(2, 1, x, bad, d, 4, 8, 4) ||
        obs_check(SIZE_MAX, 1, x, w, d, 4, 8, 4)) return 1;

    int64_t dense[64], zero[8] = {0};
    for (size_t i = 0; i < 64; ++i) dense[i] = i % 9 ? 50 : -50;
    if (!obs_check(8, 15, dense, zero, zero, 0, 0, 0)) return 1;
    dense[63] = INT64_MAX;
    if (obs_check(8, 15, dense, zero, zero, 0, 0, 0)) return 1;
    puts("Native OBS checks passed");
    return 0;
}
