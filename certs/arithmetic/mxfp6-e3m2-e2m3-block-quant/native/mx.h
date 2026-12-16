#ifndef MX_H
#define MX_H

#include <stdbool.h>
#include <stdint.h>

enum { MX_LANES = 32, MX_BYTES = 24 };
typedef enum { MX_E3M2, MX_E2M3 } mx_format;

typedef struct {
    uint8_t scale;
    uint8_t data[MX_BYTES];
} mx_block;

typedef struct {
    int32_t coefficient;
    int exponent;
} mx_product;

_Static_assert(sizeof(mx_block) == 25, "unexpected padding");

/* All arrays hold one full block and must not overlap. Codes are in [0,63].
   Units for decoded integers are 1/16 (E3M2) or 1/8 (E2M3). */
typedef struct {
    const char *name;
    void (*pack)(const uint8_t codes[32], uint8_t data[24]);
    void (*unpack)(const uint8_t data[24], uint8_t codes[32]);
    void (*decode)(mx_format f, const uint8_t codes[32], int32_t units[32]);
    /* Quantise x[i] / 4096 with the block scale already removed. */
    void (*quantise)(mx_format f, const int32_t x[32], uint8_t codes[32]);
    /* Quantise x[i] * 2^k, selecting the scale and packing the codes. */
    void (*encode)(mx_format f, const int32_t x[32], int k, mx_block *out);
    /* Return coefficient * 2^exponent, or false for either NaN scale.
       Exponent is a.scale + b.scale - 254 - (8 for E3M2 or 6 for E2M3). */
    bool (*dot)(mx_format f, const mx_block *a, const mx_block *b, mx_product *out);
} mx_kernel;

/* Callers must check CPU support before using either vector kernel. */
extern const mx_kernel mx_scalar, mx_avx2, mx_avx512f;

#endif
