#ifndef MX_DOT_H
#define MX_DOT_H

#include <stddef.h>
#include <stdint.h>

enum mx_isa { MX_SCALAR, MX_AVX2, MX_AVX512F, MX_AUTO };
enum mx_format { MX_E2M1 = 4, MX_E4M3 = 8 };
enum mx_status { MX_OK, MX_INVALID, MX_UNAVAILABLE };

/* Nonzero if this build and processor can run the selected implementation. */
int mx_supported(int isa);

/*
 * For each consecutive group of up to 32 elements write its exact dot as
 * mant[i] * 2^exp[i]. Supply ceil(n/32) entries in each E8M0 scale array
 * (sa, sb) and each output array (mant, exp). Outputs must be disjoint
 * from each other and from the inputs. No alignment beyond the indicated
 * types is required. With n == 0 all arrays may be null.
 *
 * E2M1 uses ceil(n/2) bytes per input, low nibble first. Ignore the final
 * high nibble if n is odd. E4M3 uses n bytes. Both inputs use format.
 * Integer products measure each operand in units of its least positive
 * value, 2^-1 for E2M1 or 2^-9 for E4M3 before scaling. Thus exp[i] is
 * sa[i] + sb[i] - 254 minus 2 or 18 respectively, even for a zero sum.
 * On invalid arguments or NaN return MX_INVALID. An ISA unavailable on
 * this host returns MX_UNAVAILABLE. Discard outputs on any error.
 */
int mx_dot(int format, int isa, size_t n,
           const uint8_t *a, const uint8_t *sa,
           const uint8_t *b, const uint8_t *sb,
           int64_t *mant, int16_t *exp);

enum { MX_SUM_LIMBS = 10, MX_SUM_EXP = -272 };

/*
 * Exactly sum an array of block results. Each exponent must be in
 * [-272, 252] and each mantissa must have magnitude strictly below 2^41.
 * The result is a signed 640-bit two's complement integer, least
 * significant uint64_t first, multiplied by 2^MX_SUM_EXP. The output
 * is required even for an empty sum, which accepts null input arrays.
 * Return MX_OK on success or MX_INVALID without modifying the output.
 */
int mx_reduce(size_t blocks, const int64_t *mant, const int16_t *exp,
              uint64_t out[MX_SUM_LIMBS]);

#endif
