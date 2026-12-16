#ifndef FP8_ENGINE_H
#define FP8_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum { E4M3FN, E5M2 } fp8_format;
typedef enum { SCALAR, AVX2, AVX512F, ENGINE_COUNT } fp8_backend;

#define FP8_NAN INT64_MIN
#define FP8_POS_INF INT64_MAX
#define FP8_NEG_INF (-INT64_MAX)
#define FP8_DOT_LIMIT (INT64_MAX / INT64_C(52613349376))

/* Use n elements per input and output array, with natural alignment only.
   Outputs must not overlap inputs. The original byte distinguishes zero
   signs and NaN payloads. Encode treats every int64_t input as finite. */
typedef struct {
    const char *name;
    /* Signed units of 2^-9 for E4M3FN or 2^-16 for E5M2, or sentinels above. */
    void (*decode)(fp8_format fmt, const uint8_t *codes, int64_t *out, size_t n);
    /* Signed half-units of the respective grids. At exactly zero, preserve
       bit 7 of hint[i] if hint is non-null. */
    void (*encode)(fp8_format fmt, const int64_t *twice, const uint8_t *hint,
                   bool saturate, uint8_t *out, size_t n);
    /* E4M3FN exact sum in units of 2^-18. Return false for a NaN operand
       or n > FP8_DOT_LIMIT, leaving the output unchanged. */
    bool (*dot)(const uint8_t *a, const uint8_t *b, size_t n, int64_t *out);
} fp8_engine;

/* NULL for unsupported backends. */
const fp8_engine *fp8_get(fp8_backend backend);
const fp8_engine *fp8_best(void);

/* E4M3FN sum from +0, saturating RTNE after each exact multiply-add.
   NaN operands propagate as 0x7f. */
uint8_t fp8_sequential(const uint8_t *a, const uint8_t *b, size_t n);

#endif
