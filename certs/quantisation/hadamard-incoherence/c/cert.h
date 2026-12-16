#ifndef CERT_H
#define CERT_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

typedef __int128 wide;

wide add(wide a, wide b);
wide sub(wide a, wide b);
wide mul(wide a, wide b);
wide mag(wide x);
void check(bool ok, const char *reason);

void token(const char *s);
void number(wide value);
void fraction(wide numerator, wide positive_denominator);
void end_record(void);

void make_signs(int32_t *dst, size_t n, uint32_t seed);
void transform(int32_t *v, const int32_t *signs, size_t n);
void fill_matrix(int8_t h[256][256], int n);
void structural_records(void);
void moment_records(void);
void quant_records(void);

#endif
