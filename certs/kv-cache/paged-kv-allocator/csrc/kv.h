#ifndef PAGED_KV_H
#define PAGED_KV_H

#include <stddef.h>
#include <stdint.h>

enum kv_isa { KV_SCALAR = 0, KV_AVX2, KV_AVX512F, KV_AUTO };

/* Return 1 for a supported path, 0 otherwise. Auto selects the widest path. */
int kv_supported(int isa);

/*
 * One request, row-major arrays. The caller supplies live, naturally aligned
 * buffers of at least the specified capacity. All pointers must be non-null.
 * B is 4, 8, 16 or 32. M, H and D are positive. L may be zero.
 * table[ceil(L/B)] contains distinct page numbers below M.
 * q[H,D], k[M,B,H,D] and v[M,B,H,D] contain signed 8- or 16-bit elements.
 * scores[L,H] holds dot(q[h], k[table[t/B], t%B, h]).
 * out[H,D] holds sum_t scores[t,h] * v[table[t/B], t%B, h, d].
 * Both outputs must be disjoint from each other and from the inputs.
 * Require L*D*2^(3*(bits-1)) <= INT64_MAX for all possible inputs.
 * Return 0 on success or -1 before writing on invalid arguments, unavailable
 * ISA, or insufficient scratch space to validate a large sparse table.
 */
int kv_attention(int isa, int bits, size_t B, size_t M, size_t L, size_t H,
                 size_t D, const uint32_t *table, const void *q, const void *k,
                 const void *v, int64_t *scores, int64_t *out);

/* Copy nbytes between valid, non-null, disjoint or identical byte buffers.
 * Return 0 on success, -1 on invalid arguments or unavailable ISA. */
int kv_copy(int isa, void *dst, const void *src, size_t nbytes);

#endif
