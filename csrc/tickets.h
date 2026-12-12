#ifndef TICKETS_H
#define TICKETS_H

#include "speculative.h"

/*
 * Inputs are valid count arrays as in sc_scalar. For rejection count R let
 * H = max(1, R). A uniform rank in [0, D*H) encodes a proposal ticket and
 * an independent fallback ticket. qc is the inclusive prefix sum of q.
 * Return n on an invalid rank. No randomness is generated here.
 */
size_t sc_emit(const uint32_t *p, const uint32_t *qc, const uint32_t *cdf,
               size_t n, uint64_t rank);

/* Number of ranks for output i and draft j, with 0 <= i,j < n. */
uint64_t sc_cell(const uint32_t *p, const uint32_t *q, uint32_t rejection,
                 size_t i, size_t j);

#endif
