#ifndef OM_CERT_H
#define OM_CERT_H

#include <stddef.h>
#include <stdint.h>

typedef struct { int64_t num, den; } om_ratio;

/* Row-major buffers, dimensions 1 through 6. Each entry must have positive
 * denominator and numerator greater than INT64_MIN. A return value of 1
 * means verified. Invalid data or intermediate overflow returns 0. */
int om_group(size_t n, size_t p, const om_ratio *a, const om_ratio *q,
             const om_ratio *x, const om_ratio *w, const om_ratio *qw,
             const om_ratio *gram, om_ratio norm2);
int om_pair(size_t n, const om_ratio *a, const om_ratio *b, const om_ratio *q,
            const om_ratio *r, const om_ratio *avg, const om_ratio *defect,
            om_ratio gap2);
/* A null better matrix requests optimality. A non-null matrix must be a
 * strictly better orthogonal candidate. */
int om_polar(size_t n, const om_ratio *m, const om_ratio *u,
             const om_ratio *s, const om_ratio *better);

#endif
