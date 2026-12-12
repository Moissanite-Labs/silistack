#ifndef ROPE_H
#define ROPE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum rope_isa { ROPE_SCALAR, ROPE_AVX2, ROPE_AVX512F, ROPE_AUTO };
enum rope_status {
    ROPE_OK = 0,
    ROPE_INVALID = -1,
    ROPE_UNAVAILABLE = -2,
    ROPE_RANGE = -3,
    ROPE_MISMATCH = -4
};

/* Returns one for a compiled, usable path. Auto selects the widest available. */
int rope_supported(int isa);

/*
 * All buffers must be disjoint and naturally aligned for their element type.
 * q, k, cm, cn, rq, rk hold count consecutive rows of d elements each.
 * scores holds count elements. count must be positive and d even in [2,4096].
 * Inputs q and k use pairs (x,y) in [-32767,32767]. The corresponding
 * (cos,sin) pairs cm and cn use signed Q14 in [-16384,16384].
 * Each rotated coordinate is rounded to nearest with ties away from zero.
 * Scores are exact signed dot products of those rounded coordinates.
 * No output is written on error. Use -DROPE_SCALAR_ONLY to omit SIMD.
 */
int rope_run(int isa, size_t d, size_t count,
             const int32_t *q, const int32_t *k,
             const int32_t *cm, const int32_t *cn,
             int32_t *rq, int32_t *rk, int64_t *scores);

/* Recompute all coordinates and scores using wide integer arithmetic. */
int rope_verify(size_t d, size_t count,
                const int32_t *q, const int32_t *k,
                const int32_t *cm, const int32_t *cn,
                const int32_t *rq, const int32_t *rk, const int64_t *scores);

#ifdef __cplusplus
}
#endif
#endif
