#ifndef SPECULATIVE_TREE_KERNEL_H
#define SPECULATIVE_TREE_KERNEL_H

#include <stdint.h>

enum st_isa {
    ST_AUTO = 0,
    ST_SCALAR = 1,
    ST_AVX2 = 2,
    ST_AVX512F = 3
};

enum st_status {
    ST_OK = 0,
    ST_INVALID = -1,
    ST_UNSUPPORTED = -2
};

/* Returns 1 for a usable implementation (including ST_AUTO), 0 otherwise. */
int st_available(int isa);

/*
 * All kernels require nonempty, contiguous row-major arrays of the indicated
 * dimensions. Output buffers must be disjoint from each other and all inputs.
 * Ignore outputs on any error. ST_AUTO chooses the widest available path.
 *
 * p, q, overlap, residual have shape [batch, vocab]. Each pair of rows must
 * sum to the same positive scale S, which may vary across rows. The outputs
 * are min(p,q) and p-min(p,q). accepted and rejected have shape [batch]
 * and hold the two row sums, so beta = accepted / S. The conditional law
 * after rejection is residual / rejected. A zero denominator marks an
 * unreachable branch and its entire residual row is zero.
 */
int st_mass(int isa, uint32_t batch, uint32_t vocab,
            const uint32_t *p, const uint32_t *q,
            uint32_t *overlap, uint32_t *residual,
            uint64_t *accepted, uint64_t *rejected);

/*
 * Decide count selected proposals in parallel. All four arrays have length
 * count. Gather q and overlap for the proposed token of each row, then
 * supply an independent uniform offset in [0, q). Require overlap <= q.
 * Each kept flag is the integer 1 if offset < overlap and 0 otherwise.
 */
int st_accept(int isa, uint32_t count, const uint32_t *q,
              const uint32_t *overlap, const uint32_t *offset, uint32_t *kept);

/*
 * Draw from one checked row of size vocab. Supply an independent uniform
 * ticket in [0, S) and fallback in [0, rejected), or fallback = 0 if
 * rejected = 0. The ticket picks a q interval and a uniform offset in it.
 * accepted is 1 for a kept proposal, 0 for a residual draw. token is the
 * resulting vocabulary index.
 */
int st_draw(uint32_t vocab, const uint32_t *q, const uint32_t *overlap,
            const uint32_t *residual, uint64_t ticket, uint64_t fallback,
            uint32_t *token, uint32_t *accepted);

/*
 * Verify every bit of masks[batch, nodes, ceil(nodes/64)] against
 * parents[batch, nodes]. Node 0 has parent -1. Other parents precede
 * their child. The low bit of word 0 represents node 0. Include each
 * node itself and leave all unused high bits zero. nodes <= INT32_MAX.
 */
int st_masks(int isa, uint32_t batch, uint32_t nodes,
             const int32_t *parents, const uint64_t *masks);

#endif
