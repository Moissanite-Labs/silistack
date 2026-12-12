#ifndef VP_ENGINE_H
#define VP_ENGINE_H

#include <stddef.h>
#include <stdint.h>

enum {
    ANGLES = 22,
    RADIUS = 15,
    WIDTH = 2 * RADIUS + 1,
    ETA_DEN = 8,
    H = ETA_DEN * ETA_DEN,
    ROTATIONS = ANGLES * WIDTH * WIDTH,
    PAIRS = ANGLES * (ANGLES - 1) / 2,
    VARIANCES = PAIRS * (ETA_DEN + 1)
};

/* Only bounded internal fixtures enter the kernels. See README.md for bounds. */
struct rotations {
    int32_t x[ROTATIONS], e[ROTATIONS], a[ROTATIONS], b[ROTATIONS], d[ROTATIONS];
    int64_t xt[ROTATIONS], v[ROTATIONS];
};

struct variances {
    int32_t p2[VARIANCES], q2[VARIANCES], r2[VARIANCES];
    int32_t a2[VARIANCES], b2[VARIANCES], d2[VARIANCES], k2[VARIANCES];
    int64_t posterior[VARIANCES], beta[VARIANCES], drift[VARIANCES];
};

extern struct rotations rot;
extern struct variances step;

typedef int (*check_fn)(size_t);
struct backend {
    const char *name;
    check_fn rotation, variance;
};

size_t detect(struct backend available[3]);

#endif
