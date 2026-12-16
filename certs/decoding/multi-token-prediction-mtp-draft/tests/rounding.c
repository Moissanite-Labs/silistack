/* Separate floating-point probe. The integer kernels never depend on these operations. */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128
#error "The rounding probe requires binary32 float"
#endif

static float normalized_first(const float x[3])
{
    volatile float sum = 0.0f;
    for (int i = 0; i < 3; ++i)
        sum += x[i];
    return x[0] / sum;
}

int main(void)
{
    const float p[2] = {0.50000001f, 0.49999999f};
    const float first = p[0] - 0.5f, second = p[1] - 0.5f;
    volatile float numerator = first > 0.0f ? first : 0.0f;
    volatile float denominator = numerator + (second > 0.0f ? second : 0.0f);
    if (numerator != 0.0f || denominator != 0.0f)
        return EXIT_FAILURE;
#ifdef __STDC_IEC_559__
    /* IEC 60559 defines this exceptional result under default handling. */
    volatile float result = numerator / denominator;
    if (!isnan(result))
        return EXIT_FAILURE;
    puts("binary32 zero residual: 0/0 = NaN");
#else
    puts("binary32 zero residual: division skipped without IEC 60559 support");
#endif

    const float a[3] = {2.10000003f, 0.6f, 0.29999997f};
    const float b[3] = {2.1f, 0.6f, 0.3f};
    float diff = normalized_first(a) - normalized_first(b);
    const float x[5] = {0.10000001f, 0.6f, 0.1f, 0.1f, 0.09999999f};
    const float y[5] = {0.1f, 0.6f, 0.1f, 0.1f, 0.1f};
    volatile float overlap = 0.0f;
    for (int i = 0; i < 5; ++i)
        overlap += x[i] < y[i] ? x[i] : y[i];
    printf("binary32 normalized_difference=%a rejection=%a\n", diff, 1.0f - overlap);
    return diff == -0x1p-24f && 1.0f - overlap == -0x1p-23f ? EXIT_SUCCESS : EXIT_FAILURE;
}
