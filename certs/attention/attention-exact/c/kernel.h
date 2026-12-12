#ifndef ATTENTION_KERNEL_H
#define ATTENTION_KERNEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* One attention row. Output coordinate j is numerator[j] / mass. */
typedef struct {
    int64_t maximum;
    int64_t mass;
    int64_t numerator[128];
} kernel_state;

bool kernel_has_avx512(void);
bool kernel_verify(const int64_t *fields, size_t count, bool force_scalar);

/* Caller supplies n base-2 logits in [0, 16] and n*d signed bytes, row-major.
 * The output must be disjoint. n = 256, 1024 or 4096, d = 64 or 128.
 * Tile width must be a power of two in [16, 256]. */
bool kernel_run(size_t n, size_t d, size_t tile,
                const uint8_t *scores, const int8_t *values,
                bool force_scalar, kernel_state *out);
bool kernel_fixture(size_t n, size_t d, uint8_t *scores, int8_t *values);

#endif
