#ifndef AWQ_ENGINE_H
#define AWQ_ENGINE_H

#include <stddef.h>
#include <stdint.h>

/* One lane per independent row group. The last three groups exercise tails. */
enum { G = 8, N = 4099 };
typedef struct {
    int32_t w[G][N], e[G][N], x[G][N];
} QuantInput;

typedef struct {
    int32_t q[G][N], peak[N], dot[N], scaled[N], hat7[N], err49[N];
} QuantResult;

typedef struct {
    int64_t v[G][N], p[N], r[N], a[N], b[N];
} SweepInput;

typedef struct {
    int64_t left[N], right[N], parent[N], best[N], trial[N], failed[N];
} SweepResult;

typedef void QuantKernel(const QuantInput *, QuantResult *, size_t first);
typedef void SweepKernel(const SweepInput *, SweepResult *, size_t first);

QuantKernel quant_scalar;
SweepKernel sweep_scalar;

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define X86_SIMD 1
int half_witness(float w, float x, float scale);
QuantKernel quant_avx2, quant_avx512;
SweepKernel sweep_avx2, sweep_avx512;
#endif

#endif
