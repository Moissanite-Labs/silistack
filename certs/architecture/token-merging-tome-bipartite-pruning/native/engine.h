#ifndef ENGINE_H
#define ENGINE_H
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

enum { MATCH_ROWS = 65551, MATCH_COLS = 44, SCORE_ROWS = 4099, SCORE_COLS = 8 };

/* Column-major, stride in words, half-open row interval. Each returned
   bit flags a difference in that bit position in at least one claim. */
typedef uint32_t Kernel(const uint32_t *, size_t, size_t, size_t);
Kernel match_scalar, match_avx2, match_avx512;
Kernel score_scalar, score_avx2, score_avx512;
int cascade_check(FILE *);
int precision_check(FILE *);
#endif
