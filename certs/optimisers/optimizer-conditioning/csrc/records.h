#ifndef CERT_RECORDS_H
#define CERT_RECORDS_H

#include <stdint.h>

typedef int64_t z;

/* All arithmetic below is on the fixed, bounded grids. Untrusted file bytes
 * only reach the streaming byte comparator, never the arithmetic. */
void require(int ok, const char *reason);
void begin(z tag);
void field(z x);
void rational(z numerator, z denominator);
void finish(void);
void polar_cases(void);
void rounding_cases(void);
void product_cases(void);
void momentum_cases(void);
void sign_cases(void);

#endif
