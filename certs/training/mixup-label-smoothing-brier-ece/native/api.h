#ifndef CALIBRATION_API_H
#define CALIBRATION_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(__i386__)
#define HAVE_X86 1
#else
#define HAVE_X86 0
#endif

enum { INPUTS = 8, OUTPUTS = 26 };

/* Columns are contiguous, each with exactly n signed 32-bit entries.
   The caller validates the domains in TABLE.md before dispatch. */
typedef void kernel(size_t n, const int32_t *restrict in, int32_t *restrict out);

kernel scalar;
#if HAVE_X86
kernel avx2;
kernel avx512f;
#endif
#endif
