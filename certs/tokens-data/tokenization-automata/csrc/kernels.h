#ifndef TC_KERNELS_H
#define TC_KERNELS_H

#include <stddef.h>
#include <stdint.h>

enum tc_isa { TC_SCALAR, TC_AVX2, TC_AVX512F };
enum tc_status { TC_OK, TC_INVALID, TC_UNSUPPORTED, TC_NOMEM };

/* Compile with TC_SCALAR_ONLY for a baseline build. */
int tc_available(int isa);

/* The following calls return a tc_status. Supply disjoint buffers of at
   least the documented lengths. Zero-length arrays may be null. */

/* One class per byte. Digit 1, ASCII letter 2, JSON whitespace 4,
   high bit set 8, other 0. */
int tc_scan(int isa, const uint8_t *bytes, size_t n, uint8_t *classes);

/* Rule r consists of pairs[2*r], pairs[2*r+1] and creates ID 256+r.
   Supply n output slots and one count. Limits are UINT32_MAX/3 bytes
   and INT32_MAX rules, subject to address space and allocation limits. */
int tc_encode(int isa, const uint8_t *bytes, size_t n, const uint32_t *pairs,
              size_t nrules, uint32_t *out, size_t *count);

/* Row-major total transition table [states][256], 0/1 finals[states].
   Token i spans blob[offsets[i]..offsets[i+1]) with offsets[0] = 0.
   Supply vocab+1 offsets and at least offsets[vocab] bytes of storage.
   Outputs are live[states], lift[states][vocab], and masks with
   ceil(vocab/64) words per state, least significant bit first. */
int tc_dfa(const uint32_t *table, size_t states, const uint8_t *finals,
           const uint8_t *blob, const size_t *offsets, size_t vocab,
           uint8_t *live, uint32_t *lift, uint64_t *masks);

/* Elementwise intersection of two arrays of words. */
int tc_and(int isa, const uint64_t *a, const uint64_t *b, size_t words,
           uint64_t *out);

#endif
