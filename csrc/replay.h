#ifndef AD_REPLAY_H
#define AD_REPLAY_H

#include <stdint.h>

enum { AD_SCALAR, AD_AVX2, AD_AVX512F, AD_AUTO };
enum { AD_OK, AD_INVALID, AD_UNAVAILABLE, AD_NOMEM, AD_BAD_SCHEDULE };
enum { AD_MAX_LENGTH = 128, AD_MAX_SLOTS = 8, AD_MAX_BATCH = 4096 };

int ad_supported(int isa);

/*
 * length and batch are positive. slots = 0 requests the full tape.
 * Both buffers contain six consecutive rows of batch signed Q16 integers.
 * Input:  x, y, ux, uy, vx, vy.  Output:  final x, y, Ju, J^T v.
 * Each input magnitude must be <= 2^24. y, uy and vx must be multiples
 * of 256. Input and output may coincide. stats must be a separate array.
 * On success stats receives total extra steps, peak snapshots, maximum
 * extra evaluations of one step, and the ISA actually used.
 */
int ad_run(int isa, int length, int slots, int batch,
           const int64_t *input, int64_t *output, int stats[4]);

#endif
