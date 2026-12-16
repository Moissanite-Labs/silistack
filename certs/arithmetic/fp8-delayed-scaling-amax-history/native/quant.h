#ifndef FP8_QUANT_H
#define FP8_QUANT_H

#include <stddef.h>
#include <stdint.h>

/* Raw binary32 inputs. fmt selects E4M3 (0) or E5M2 (1), sat selects
 * non-saturating (0) or saturating (1) conversion. Results contain the
 * signed FP8 code in bits 0..7 and three independent event flags.
 * NaNs retain their sign with magnitude 0x7f and raise no flags.
 * Callers select a supported ISA. Buffers may coincide or be disjoint. */
enum {
    ABOVE_MAX = 1u << 8,     /* unrounded magnitude exceeds finite maximum */
    RNE_OVERFLOW = 1u << 9,  /* rounded magnitude exceeds finite maximum */
    FLUSHED = 1u << 10       /* non-zero finite magnitude becomes zero */
};

void quant_scalar(const uint32_t *input, uint32_t *output, size_t n,
                  unsigned fmt, unsigned sat);
void quant_avx2(const uint32_t *input, uint32_t *output, size_t n,
                unsigned fmt, unsigned sat);
void quant_avx512(const uint32_t *input, uint32_t *output, size_t n,
                  unsigned fmt, unsigned sat);

#endif
