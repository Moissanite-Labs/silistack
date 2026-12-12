#ifndef OM_BLOCKS_H
#define OM_BLOCKS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { OM_AUTO = 0, OM_SCALAR = 1, OM_AVX2 = 2, OM_AVX512F = 4 };
enum { OM_OK = 0, OM_INVALID = -1, OM_UNAVAILABLE = -2, OM_MISMATCH = -3 };
#define OM_ONE INT32_C(1073741824)

/* OR of the available paths. Pass one path or OM_AUTO to each call. */
unsigned om_available(void);

/*
 * Each array holds n int32_t entries. For block i, compute
 *     (u, v) = (c*x - s*y, s*x + c*y) / 2^30
 * with one nearest rounding per component (ties away from zero) followed
 * by int32 saturation. c and s must lie in [-OM_ONE, OM_ONE]. This is a
 * component bound only. The caller supplies the intended rotation.
 *
 * Arrays may be null when n is zero. Writable arrays must be disjoint
 * from one another and from inputs. No writes occur on an error.
 */
int om_apply(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
             const int32_t *x, const int32_t *y, int32_t *u, int32_t *v);

/* Compose with another coefficient pair. Also range-check x and y.
 * Saturate each rounded output to [-OM_ONE, OM_ONE] for reuse by
 * om_apply, including when rounding the inputs inflated their norms. */
int om_fuse(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
            const int32_t *x, const int32_t *y, int32_t *u, int32_t *v);

/* Check claimed results using separate scalar arithmetic. The selector
 * checks availability of the claimed path. OM_MISMATCH means that at
 * least one component is wrong for an otherwise valid call. */
int om_verify(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
              const int32_t *x, const int32_t *y, const int32_t *u, const int32_t *v);
int om_verify_fuse(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
                   const int32_t *x, const int32_t *y, const int32_t *u, const int32_t *v);

#ifdef __cplusplus
}
#endif
#endif
