#ifndef FP4_ENGINE_H
#define FP4_ENGINE_H

#include <stddef.h>
#include <stdint.h>

enum { LIMIT = 1 << 20, MAX_ENGINES = 3 };

/*
 * All buffers are disjoint. Inputs satisfy |x| <= LIMIT, 0 <= s <= LIMIT.
 * Blocks have width 16 or 32. Scale zero requests the all-zero encoding.
 * Even coordinates go in the low nibble. The decoder outputs 2*s*q.
 * H16 transforms columns in a 16-by-count matrix, count a multiple of 8.
 */
struct engine {
    const char *name;
    void (*encode)(size_t blocks, size_t width, const int32_t *x,
                   const int32_t *scale, uint8_t *packed);
    void (*decode)(size_t blocks, size_t width, const uint8_t *packed,
                   const int32_t *scale, int32_t *twice);
    void (*h16)(size_t count, const int64_t *x, int64_t *y);
};

/* Enumerate supported engines in dispatch order, fastest ISA last. */
size_t available(const struct engine **engines);
int benchmark(const struct engine **engines, size_t n);

#endif
