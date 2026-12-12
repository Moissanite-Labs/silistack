#ifndef KV_H
#define KV_H

#include <stddef.h>
#include <stdint.h>

enum kv_isa { KV_SCALAR, KV_AVX2, KV_AVX512F, KV_AUTO };
enum kv_status { KV_OK = 0, KV_INVALID = -1, KV_UNAVAILABLE = -2 };
enum { KV_BLOCK = 64, KV_MAX_RANK = 65536, KV_MAX_LENGTH = 16777216 };

/* Return 1 for an available implementation, 0 otherwise. */
int kv_available(int isa);

/*
 * q contains rank signed bytes. Each cache row contains rank signed
 * two's-complement fields of width bits (2, 4 or 8), least significant
 * field first, with zero padding through the last byte. scales has one
 * signed multiplier per row per block of up to 64 consecutive coordinates.
 * out[t] is the sum of the scaled block dot products in row t.
 *
 * All sizes count elements and must match exactly. length and rank are
 * positive and bounded above as declared above. Provide valid, naturally
 * aligned arrays. The output must not overlap any input. On parameter or
 * padding errors, or if the requested ISA is unavailable, out is unchanged.
 */
int kv_scores(int isa, unsigned bits, size_t length, size_t rank,
              const int8_t *q, size_t nq, const uint8_t *cache, size_t ncache,
              const int32_t *scales, size_t nscales, int64_t *out, size_t nout);

#endif
