#include "kernel.h"

#include <stdio.h>
#include <string.h>

/* Exercise values outside the generator's range. In particular at B=256
 * the first column of an all-equal tile reaches INT32_MIN exactly. */
static uint8_t scores[4096];
static int8_t values[4096 * 128];

static bool boundary(size_t n, size_t d, size_t tile, int pattern, bool force_scalar) {
    for (size_t i = 0; i < n; i++) {
        switch (pattern) {
        case 0: scores[i] = 0; break;
        case 1: scores[i] = 16; break;
        case 2: scores[i] = i == n - 1 ? 16 : 0; break;
        case 3: scores[i] = i ? 0 : 16; break;
        default: scores[i] = (uint8_t)(17 * i / n); break;
        }
        for (size_t j = 0; j < d; j++) {
            switch (j % 4) {
            case 0: values[i*d + j] = INT8_MIN; break;
            case 1: values[i*d + j] = INT8_MAX; break;
            case 2: values[i*d + j] = 0; break;
            default: values[i*d + j] = i % 2 ? -1 : 1; break;
            }
        }
    }
    kernel_state result;
    if (!kernel_run(n, d, tile, scores, values, force_scalar, &result)) return false;
    int max_score = pattern ? 16 : 0;
    if (result.maximum != max_score) return false;
    int64_t mass = 0, alternating = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t w = 65536 * (INT64_C(1) << scores[i]) / (1 << max_score);
        mass += w;
        alternating += (i % 2 ? -w : w);
    }
    int64_t expected[] = {-128 * mass, 127 * mass, 0, alternating};
    if (result.mass != mass) return false;
    for (size_t j = 0; j < d; j++)
        if (result.numerator[j] != expected[j % 4]) return false;
    return true;
}

int main(void) {
    unsigned valid = 0, invalid = 0;
    kernel_state out;
    int64_t fields[132] = {256, 64};
    for (size_t n = 256; n <= 4096; n *= 4)
        for (size_t d = 64; d <= 128; d *= 2)
            for (size_t b = 16; b <= 256; b *= 2)
                for (int p = 0; p < 5; p++)
                    for (int force = 0; force < 2; force++) {
                        if (!boundary(n, d, b, p, force)) {
                            fprintf(stderr, "failed n=%zu d=%zu B=%zu pattern=%d force=%d\n",
                                    n, d, b, p, force);
                            return 1;
                        }
                        valid++;
                    }

#define REJECT(call) do {                               \
        if (call) {                                     \
            fputs("accepted " #call "\n", stderr);      \
            return 1;                                   \
        }                                               \
        invalid++;                                      \
    } while (0)
    memset(scores, 0, sizeof(scores));
    REJECT(kernel_run(256, 64, 16, NULL, values, false, &out));
    REJECT(kernel_run(256, 64, 16, scores, NULL, false, &out));
    REJECT(kernel_run(256, 64, 16, scores, values, true, NULL));
    REJECT(kernel_run(SIZE_MAX, 64, 16, scores, values, false, &out));
    REJECT(kernel_run(256, 65, 16, scores, values, false, &out));
    REJECT(kernel_run(256, 64, 0, scores, values, true, &out));
    REJECT(kernel_run(256, 64, 17, scores, values, false, &out));
    REJECT(kernel_run(4096, 64, 512, scores, values, false, &out));
    scores[255] = 17;
    REJECT(kernel_run(256, 64, 16, scores, values, false, &out));
    scores[0] = UINT8_MAX;
    REJECT(kernel_run(256, 64, 16, scores, values, true, &out));
    REJECT(kernel_verify(NULL, 68, false));
    REJECT(kernel_verify(fields, 0, true));
    REJECT(kernel_verify(fields, 67, false));
    REJECT(kernel_verify(fields, 69, true));
    REJECT(kernel_verify(fields, 68, false));
    fields[0] = INT64_MIN;
    REJECT(kernel_verify(fields, 68, true));
    fields[0] = 4096;
    fields[1] = INT64_MAX;
    REJECT(kernel_verify(fields, 68, false));
#undef REJECT
    printf("kernel boundaries valid=%u rejected=%u\n", valid, invalid);
    return 0;
}
