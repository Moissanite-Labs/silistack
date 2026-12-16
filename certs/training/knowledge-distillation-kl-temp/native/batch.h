#ifndef BATCH_H
#define BATCH_H

#include <stdint.h>

enum { K = 8, DEN = 128, ROWS = 1027, STRIDE = (ROWS + 7) / 8 * 8 };
enum { A, B = A + K, T = B + K, S = T + K, INPUTS = S + K };
enum {
    FORWARD, REVERSE, DEFECT, RAW, CENTER, GAUGE,
    GRAD, SECOND = GRAD + K, GIBBS = SECOND + K, OUTPUTS
};

/* One consecutive block per class/field. Each vector lane owns a full row. */
typedef struct { _Alignas(64) int64_t v[INPUTS][STRIDE]; } Inputs;
typedef struct { _Alignas(64) int64_t v[OUTPUTS][STRIDE]; } Results;

typedef void (*Kernel)(const Inputs *, Results *);
typedef struct {
    const char *name;
    Kernel kl;
    Kernel logits;
} Backend;

enum { MAX_BACKENDS = 3 };
int dispatch(Backend list[MAX_BACKENDS]);

#endif
