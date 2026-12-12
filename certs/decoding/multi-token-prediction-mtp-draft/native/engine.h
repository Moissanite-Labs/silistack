#ifndef MTP_ENGINE_H
#define MTP_ENGINE_H

#include <stddef.h>
#include <stdint.h>

/* One lane per verify pass. All input probabilities have denominator D.
 * Each column is contiguous. The final eight columns are token-level checks. */
enum { D = 16, K = 6, V = 4, COUNT = 4099, STRIDE = (COUNT + 7) / 8 * 8, DEN = 1 << (4 * K) };
enum { RATE, ALPHA = RATE + K, HEAD, KV, P, Q = P + V, FIRST = Q + V,
       AFTER_YES, AFTER_NO, INPUTS };
enum { HETERO, UNIFORM, MARGIN, OPTIMUM = MARGIN + K, GAIN, OVERLAP,
       RESIDUAL, BIAS, ACCEPTED, EXCESS = ACCEPTED + V, OUTPUTS = EXCESS + V };
typedef struct { _Alignas(64) int64_t col[INPUTS][STRIDE]; } Batch;
typedef struct { _Alignas(64) int64_t col[OUTPUTS][STRIDE]; } Results;
typedef void (*Kernel)(const Batch *, Results *, size_t);

typedef struct {
    const char *name;
    Kernel run;
} Engine;

/* In increasing order of vector width, unavailable paths omitted. */
size_t detect(Engine engines[3]);

#endif
