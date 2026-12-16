#ifndef ENGINE_H
#define ENGINE_H
#include <stdint.h>
#include <stddef.h>

enum { ROWS = 65549, INPUTS = 10, OUTPUTS = 17, COLS = INPUTS + OUTPUTS };
/* All columns are contiguous, with stride in words. Output starts at column 10.
   Call only on checked rows. No implementation may touch a lane beyond count. */
typedef void kernel(const uint32_t *in, uint32_t *out, size_t count, size_t stride);
kernel scalar, avx2, avx512;

enum { SYMBOLS = 262 };
int read_codes(const char *file);
int verify_paths(const uint32_t *data, size_t count, size_t stride);
int enumerate_cuts(const uint32_t *data, size_t count, size_t stride);
#endif
