#ifndef MOE_ROUTING_H
#define MOE_ROUTING_H

#include <stddef.h>
#include <stdint.h>

enum { MOE_AUTO = 0, MOE_SCALAR = 1, MOE_AVX512F = 2 };
enum { MOE_OK = 0, MOE_INVALID = 1, MOE_UNAVAILABLE = 2, MOE_NONFINITE = 3 };

typedef struct {
    uint32_t *choice;   /* T*k expert IDs in descending priority within each token */
    uint32_t *slot;     /* T*k indices into scatter, UINT32_MAX on overflow */
    uint32_t *offset;   /* E+1 exclusive scan. Expert e gets [offset[e], offset[e+1]). */
    uint32_t *scatter;  /* T*k inverse slot map, padded with UINT32_MAX */
} MoeOutput;

/* Linux CPU flag and instruction/OS support. Define MOE_DISABLE_AVX512 at
 * compile time to exclude the vector implementation entirely. */
int moe_has_avx512f(void);

/* Row-major T by E scores, E biases and disjoint caller-owned output buffers.
 * Use binary32 round-to-nearest-even and gradual underflow. Shifted scores
 * must be finite. Equal shifted scores favor lower expert IDs. Full experts
 * discard subsequent assignments in token order. scatter[j]/k gives a token
 * ID and scatter[j]%k its rank. T > 0, T*k <= UINT32_MAX, E in {8,16,64,128},
 * k in {1,2,4,8}. Capacity can be zero. Outputs are unspecified on error. */
int moe_route(const float *scores, const float *bias, uint32_t tokens,
              uint32_t experts, uint32_t k, uint32_t capacity,
              MoeOutput out, int backend);

/* Exact integer certificate verifier. */
int moe_verify(const int64_t *fields, size_t n);

#endif
