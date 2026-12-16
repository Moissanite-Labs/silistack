/* Observe nontrapping IEC 60559 behavior, including the invalid flag. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

int main(void) {
#if defined(__STDC_IEC_559__) && FLT_MANT_DIG == 24 && FLT_RADIX == 2
    volatile float zero = 0.0f;
    volatile float buffer = 1.0e7f;
    volatile float update = 0.1f;
    volatile float next = buffer + update;
    if (next != buffer || feclearexcept(FE_ALL_EXCEPT) != 0) {
        return 1;
    }
    volatile float masked_mean = zero / zero;
    if (!isnan(masked_mean) || !fetestexcept(FE_INVALID)) {
        return 1;
    }
    puts("ieee PASS masked_mean=NaN invalid=1 absorbed=1");
#else
    puts("ieee SKIP requires IEC 60559 binary32");
#endif
    return 0;
}
