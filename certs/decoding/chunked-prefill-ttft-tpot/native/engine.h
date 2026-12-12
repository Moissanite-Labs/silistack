#ifndef ENGINE_H
#define ENGINE_H

#include <stdint.h>

/* Eight independent workloads per call. A zero length marks a spare lane.
 * Only slots 1..P of each lane's budget grid have defined results.
 * Pack ceil(LIMIT / b) slots per budget b in ascending budget order.
 * Their sum is 1713 for LIMIT = 256. Only ceil(P / b) ticks are live. */
enum { LANES = 8, LIMIT = 256, TICKS = 1713 };
enum { P, D, A, W, K, TT_CAP, IT_CAP, INPUTS };
enum { LINEAR, KV, TTFT, WORST, TT_OK, IT_OK, BOTH, METRICS };
typedef int64_t lanes[LANES];
typedef struct { lanes arg[INPUTS]; } batch;
typedef struct {
    lanes budget[LIMIT + 1][METRICS];
    lanes impossible;
    lanes tick[TICKS];
} results;

/* Validated inputs: 1 <= P <= 256, 1 <= D <= 128, 1 <= A,W,K <= 65536,
 * caps in [0, 2^40]. Each product fits in 25 bits, total time in 33.
 * The packed 32x32 -> 64 multiplies use the low half of each 64-bit lane,
 * which contains the entire nonnegative factor. */
#define MAX_CAP (INT64_C(1) << 40)
typedef void (*kernel)(const batch *, results *);
void scalar(const batch *in, results *out);
#if !defined(SCALAR_ONLY) && (defined(__x86_64__) || defined(__i386__))
#define PACKED_ENGINES 1
void avx2(const batch *in, results *out);
void avx512f(const batch *in, results *out);
#endif

#endif
