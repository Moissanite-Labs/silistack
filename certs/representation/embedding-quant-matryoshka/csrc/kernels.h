#ifndef EQ_KERNELS_H
#define EQ_KERNELS_H

#include <stddef.h>
#include <stdint.h>

enum eq_isa { EQ_AUTO, EQ_SCALAR, EQ_AVX2, EQ_AVX512F };

int eq_supported(int isa); /* 1 for available paths, including EQ_AUTO */
int eq_best(void);         /* best available explicit path */

/*
 * Score n consecutive documents, each ceil(d/8) bytes. Within each byte,
 * coordinate zero uses the low bit. Set means +1, clear means -1. Unused
 * high bits are ignored. The binary query has the same packing. The
 * asymmetric query contains d signed bytes, including -128 if desired.
 * scores must have space for n signed dot products and overlap neither input.
 *
 * Return 0 on success, -1 on unsupported isa, invalid size or null pointer.
 * Require 1 <= d <= INT64_MAX/128. For n == 0 pointers may be null.
 * Callers supply valid buffers of the stated sizes.
 */
int eq_binary(int isa, size_t d, size_t n, const uint8_t *query,
              const uint8_t *docs, int64_t *scores);
int eq_asymmetric(int isa, size_t d, size_t n, const int8_t *query,
                  const uint8_t *docs, int64_t *scores);

#endif
