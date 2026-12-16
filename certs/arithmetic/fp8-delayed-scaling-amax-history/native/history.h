#ifndef FP8_HISTORY_H
#define FP8_HISTORY_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* The driver compares every available kernel with the expected words. */
int verify_batch(const uint32_t *input, const uint32_t *expected, size_t n,
                 unsigned fmt, unsigned sat);

/* Consume one complete little-endian history fixture. Return 1 on success. */
int verify_history(FILE *stream);

#endif
