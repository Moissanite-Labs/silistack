#ifndef KERNEL_H
#define KERNEL_H

#include "exact.h"
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#include <immintrin.h>
#define KERNEL_X86 1
#else
#define KERNEL_X86 0
#endif

static int avx_available(void) {
#if KERNEL_X86
    /* GCC/Clang's runtime test includes OS support for the extended state. */
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") != 0;
#else
    return 0;
#endif
}

typedef struct {
    int length, dim;
    uint8_t *shift;
    int32_t *input, *weight, *reference, *output;
} KernelData;

static void *kernel_alloc(size_t count, size_t bytes) {
    void *memory = calloc(count, bytes);
    if (!memory) fail("kernel allocation");
    return memory;
}

static int64_t kernel_exact_divide(int64_t value, unsigned shift) {
    if (shift >= 63) fail("kernel shift range");
    int64_t divisor = INT64_C(1) << shift;
    if (value % divisor != 0) fail("inexact dyadic shift");
    return value / divisor;
}

static int32_t kernel_state(Wide x) {
    if (x < -2048 || x > 2048) fail("kernel state bound");
    return (int32_t)x;
}

/* Generate the input once. None of the scans has access to the generating
 * sequence. A separate sequential recurrence checks the domain preconditions. */
static KernelData kernel_data(int length, int dim, int seed) {
    if ((length != 256 && length != 1024 && length != 4096 && length != 16384)
        || (dim != 64 && dim != 128) || seed < 0 || seed > 255) fail("kernel shape");
    size_t cells = (size_t)length * dim;
    KernelData k = {length, dim, kernel_alloc(length, sizeof(uint8_t)),
        kernel_alloc(cells, sizeof(int32_t)), kernel_alloc(cells, sizeof(int32_t)),
        kernel_alloc(cells, sizeof(int32_t)), kernel_alloc(cells, sizeof(int32_t))};
    const uint8_t pattern[8] = {1, 2, 1, 3, 2, 1, 1, 2};
    int32_t prev[128] = {0};
    int p = 0;
    for (int t = 0; t < length; ++t) {
        unsigned s = k.shift[t] = pattern[(t + t / 8 + seed) % 8];
        if (s < 1 || s > 3) fail("kernel gate");
        p += (int)s;
        if (t % 8 == 7) {
            if (p != 13) fail("kernel block shift");
            p = 0;
        }
        for (int d = 0; d < dim; ++d) {
            int z = (t + 1) * (257 + 3 * (d + 1)) + (d + 1) * 641 + seed * 7919;
            int32_t h = 16 * (((z ^ (z >> 7) ^ (z >> 15)) & 255) - 128);
            int32_t b = h - (int32_t)kernel_exact_divide(prev[d], s);
            if (b < -3072 || b > 3072 || b % 2) fail("kernel input bound");
            k.input[t * dim + d] = b;
            int sign = ((t + d + seed) & 1) ? -1 : 1;
            k.weight[t * dim + d] = sign * (1 + ((d / 2) & 1));
            prev[d] = h;
        }
    }

    for (int t = 0; t < length; ++t) {
        for (int d = 0; d < dim; ++d) {
            int i = t * dim + d;
            int64_t h = t ? k.reference[i - dim] : 0;
            k.reference[i] = kernel_state(kernel_exact_divide(h, k.shift[t]) + k.input[i]);
        }
    }
    return k;
}

static void kernel_free(KernelData k) {
    free(k.shift);
    free(k.input);
    free(k.weight);
    free(k.reference);
    free(k.output);
}

/* Short intervals mean (h+v)/2^p. Longer intervals mean v+(h-u)/2^p.
 * For p >= 13 there can be only one admissible integral incoming state u.
 * Recover it from the negative residue of the interval numerator. */
typedef struct { int p, u, v; } KernelMap;

static KernelMap kernel_map(int p, Wide numerator) {
    if (p < 0 || p > 104) fail("kernel map exponent");
    if (p < 13) {
        if (numerator < INT32_MIN || numerator > INT32_MAX) fail("kernel numerator");
        return (KernelMap){p, 0, (int)numerator};
    }
    Wide divisor = (Wide)1 << p;
    Wide u = -(numerator % divisor);
    if (u > divisor / 2) u -= divisor;
    if (u < -divisor / 2) u += divisor;
    Wide v = checked_add(numerator, u) / divisor;
    return (KernelMap){p, kernel_state(u), kernel_state(v)};
}

static KernelMap kernel_join(KernelMap left, KernelMap right) {
    int p = left.p + right.p;
    if (left.p < 13 && right.p < 13) {
        int64_t z = left.v + (int64_t)right.v * (1 << left.p);
        return kernel_map(p, z);
    }
    if (left.p < 13) {
        int64_t u = (int64_t)right.u * (1 << left.p) - left.v;
        return (KernelMap){p, kernel_state(u), right.v};
    }
    if (right.p < 13) {
        int64_t v = kernel_exact_divide((int64_t)left.v + right.v, right.p);
        return (KernelMap){p, left.u, kernel_state(v)};
    }
    if (left.v != right.u) fail("kernel affine junction");
    return (KernelMap){p, left.u, right.v};
}

static int32_t kernel_from_zero(KernelMap prefix) {
    if (prefix.p < 13) return kernel_state(kernel_exact_divide(prefix.v, prefix.p));
    if (prefix.u != 0) fail("kernel initial state");
    return prefix.v;
}

static void kernel_blelloch(KernelData k) {
    KernelMap *tree = kernel_alloc(k.length, sizeof(KernelMap));
    for (int d = 0; d < k.dim; ++d) {
        for (int t = 0; t < k.length; ++t) {
            int p = k.shift[t];
            tree[t] = kernel_map(p, (int64_t)k.input[t * k.dim + d] * (1 << p));
        }
        for (int span = 1; span < k.length; span *= 2) {
            for (int r = 2 * span - 1; r < k.length; r += 2 * span)
                tree[r] = kernel_join(tree[r - span], tree[r]);
        }
        tree[k.length - 1] = (KernelMap){0, 0, 0};
        for (int span = k.length / 2; span; span /= 2) {
            for (int r = 2 * span - 1; r < k.length; r += 2 * span) {
                KernelMap first = tree[r - span];
                tree[r - span] = tree[r];
                tree[r] = kernel_join(tree[r], first);
            }
        }
        for (int t = 0; t < k.length; ++t) {
            int i = t * k.dim + d;
            int p = k.shift[t];
            KernelMap leaf = kernel_map(p, (int64_t)k.input[i] * (1 << p));
            int32_t h = kernel_from_zero(kernel_join(tree[t], leaf));
            if (h != k.reference[i]) fail("kernel Blelloch mismatch");
        }
    }
    free(tree);
}

/* Eight-token balanced inclusive prefix. For each token i the shifted
 * numerator is sum_{j<=i} 2^p_j b_j. All sums including carry are smaller
 * than 2^26 in magnitude. Divisibility is checked by the reference pass. */
_Static_assert((-2 >> 1) == -1, "requires arithmetic signed right shift");

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
static void kernel_scalar(int length, int dim, const uint8_t *shift,
                          const int32_t *restrict input, int32_t *restrict output) {
    for (int t = 0; t < length; t += 8) {
        int p[8], s = 0;
        for (int i = 0; i < 8; ++i) p[i] = (s += shift[t + i]);
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
        for (int d = 0; d < dim; ++d) {
            int j = t * dim + d;
            int32_t carry = t ? output[j - dim] : 0;
            int32_t x[8];
            for (int i = 0; i < 8; ++i) x[i] = input[j + i * dim] * (1 << p[i]);
            for (int i = 1; i < 8; i += 2) x[i] += x[i - 1];
            x[3] += x[1];
            x[7] += x[5];
            x[7] += x[3];
            x[5] += x[3];
            for (int i = 2; i < 8; i += 2) x[i] += x[i - 1];
            for (int i = 0; i < 8; ++i) output[j + i * dim] = (carry + x[i]) >> p[i];
        }
    }
}

#if KERNEL_X86
__attribute__((target("avx512f"), noinline))
static void kernel_avx(int length, int dim, const uint8_t *shift,
                       const int32_t *restrict input, int32_t *restrict output) {
    for (int t = 0; t < length; t += 8) {
        __m512i p[8];
        int s = 0;
        for (int i = 0; i < 8; ++i) p[i] = _mm512_set1_epi32(s += shift[t + i]);
        for (int d = 0; d < dim; d += 16) {
            int j = t * dim + d;
            __m512i carry = t ? _mm512_loadu_si512(output + j - dim) : _mm512_setzero_si512();
            __m512i x[8];
            for (int i = 0; i < 8; ++i)
                x[i] = _mm512_sllv_epi32(_mm512_loadu_si512(input + j + i * dim), p[i]);
            for (int i = 1; i < 8; i += 2) x[i] = _mm512_add_epi32(x[i], x[i - 1]);
            x[3] = _mm512_add_epi32(x[3], x[1]);
            x[7] = _mm512_add_epi32(x[7], x[5]);
            x[7] = _mm512_add_epi32(x[7], x[3]);
            x[5] = _mm512_add_epi32(x[5], x[3]);
            for (int i = 2; i < 8; i += 2) x[i] = _mm512_add_epi32(x[i], x[i - 1]);
            for (int i = 0; i < 8; ++i) {
                __m512i h = _mm512_srav_epi32(_mm512_add_epi32(carry, x[i]), p[i]);
                _mm512_storeu_si512(output + j + i * dim, h);
            }
        }
    }
}

/* Each dot product, including any partial sum, is bounded by 2*3072*128. */
__attribute__((target("avx512f")))
static int kernel_avx_dot(const int32_t *w, const int32_t *b, int dim) {
    __m512i sum = _mm512_setzero_si512();
    for (int d = 0; d < dim; d += 16) {
        __m512i term = _mm512_mullo_epi32(_mm512_loadu_si512(w + d), _mm512_loadu_si512(b + d));
        sum = _mm512_add_epi32(sum, term);
    }
    return _mm512_reduce_add_epi32(sum);
}
#endif

static int kernel_dot(const int32_t *w, const int32_t *b, int dim, int vector) {
#if KERNEL_X86
    if (vector) return kernel_avx_dot(w, b, dim);
#else
    (void)vector;
#endif
    int sum = 0;
    for (int d = 0; d < dim; ++d) sum += w[d] * b[d];
    return sum;
}

static void kernel_ssd(KernelData k, int chunk, int vector) {
    int blocks = k.length / chunk;
    KernelMap *prefix = kernel_alloc((size_t)blocks * k.dim, sizeof(KernelMap));
    Wide scale[64];
    for (int q = 0; q < blocks; ++q) {
        int t = q * chunk, p = 0;
        for (int j = 0; j < chunk; ++j)
            scale[j] = (Wide)1 << (p += k.shift[t + j]);
        for (int d = 0; d < k.dim; ++d) {
            Wide z = 0;
            for (int j = 0; j < chunk; ++j) {
                int32_t b = k.input[(t + j) * k.dim + d];
                z = checked_add(z, checked_mul(scale[j], b));
            }
            prefix[q * k.dim + d] = kernel_map(p, z);
        }
    }

    /* Inclusive Kogge-Stone over chunks. Descending q preserves old inputs. */
    for (int step = 1; step < blocks; step *= 2) {
        for (int q = blocks - 1; q >= step; --q) {
            for (int d = 0; d < k.dim; ++d) {
                int i = q * k.dim + d;
                prefix[i] = kernel_join(prefix[i - step * k.dim], prefix[i]);
            }
        }
    }

    for (int q = 0; q < blocks; ++q) {
        int t = q * chunk, p = 0;
        int32_t carry[128];
        Wide local[128] = {0};
        for (int d = 0; d < k.dim; ++d)
            carry[d] = q ? kernel_from_zero(prefix[(q - 1) * k.dim + d]) : 0;
        for (int i = 0; i < chunk; ++i) {
            int row = (t + i) * k.dim;
            const int32_t *w = k.weight + row;
            scale[i] = (Wide)1 << (p += k.shift[t + i]);
            Wide attention = 0;
            for (int j = 0; j <= i; ++j) {
                const int32_t *b = k.input + (t + j) * k.dim;
                int dot = kernel_dot(w, b, k.dim, vector);
                attention = checked_add(attention, checked_mul(scale[j], dot));
            }
            Wide boundary = kernel_dot(w, carry, k.dim, vector);
            int y = kernel_dot(w, k.reference + row, k.dim, 0);
            if (checked_add(attention, boundary) != checked_mul(y, scale[i]))
                fail("kernel SSD projection mismatch");
            for (int d = 0; d < k.dim; ++d) {
                Wide term = checked_mul(k.input[row + d], scale[i]);
                local[d] = checked_add(local[d], term);
                Wide h = checked_mul(k.reference[row + d], scale[i]);
                if (checked_add(local[d], carry[d]) != h) fail("kernel SSD state mismatch");
                if (i + 1 == chunk && kernel_from_zero(prefix[q * k.dim + d]) != k.reference[row + d])
                    fail("kernel SSD summary mismatch");
            }
        }
    }
    free(prefix);
}

/* Intentional modulo 2^64 arithmetic, only in the word checksum. */
static uint64_t kernel_check(KernelData k) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int i = 0; i < k.length * k.dim; ++i) {
        if (k.output[i] != k.reference[i]) fail("kernel prefix mismatch");
        hash = (hash ^ (uint32_t)k.output[i]) * UINT64_C(1099511628211);
    }
    return hash;
}

typedef void (*ScanFn)(int, int, const uint8_t *, const int32_t *, int32_t *);

static uint64_t kernel(int length, int dim, int seed, int force_scalar) {
    KernelData k = kernel_data(length, dim, seed);
    int vector = !force_scalar && avx_available();
    kernel_blelloch(k);
    kernel_ssd(k, 16, vector);
    kernel_ssd(k, 64, vector);
    kernel_scalar(length, dim, k.shift, k.input, k.output);
    uint64_t hash = kernel_check(k);
#if KERNEL_X86
    if (vector) {
        memset(k.output, 0x55, (size_t)length * dim * sizeof(int32_t));
        kernel_avx(length, dim, k.shift, k.input, k.output);
        if (kernel_check(k) != hash) fail("kernel checksum mismatch");
    }
#endif
    kernel_free(k);
    return hash;
}

static int64_t kernel_ns(void) {
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0) fail("clock");
    return stamp.tv_sec * INT64_C(1000000000) + stamp.tv_nsec;
}

static void kernel_measure(KernelData k, const char *mode, ScanFn run) {
    int64_t times[5];
    run(k.length, k.dim, k.shift, k.input, k.output);
    uint64_t hash = kernel_check(k);
    for (int trial = 0; trial < 5; ++trial) {
        int64_t start = kernel_ns();
        run(k.length, k.dim, k.shift, k.input, k.output);
        times[trial] = kernel_ns() - start;
        if (times[trial] <= 0 || kernel_check(k) != hash) fail("invalid timing run");
    }
    printf("%s %d %d %" PRIu64, mode, k.length, k.dim, hash);
    for (int trial = 0; trial < 5; ++trial) printf(" %" PRId64, times[trial]);
    putchar('\n');
}

static void kernel_bench(int length, int dim, int seed, int force_scalar) {
    KernelData k = kernel_data(length, dim, seed);
    kernel_measure(k, "scalar", kernel_scalar);
#if KERNEL_X86
    if (!force_scalar && avx_available()) kernel_measure(k, "avx512f", kernel_avx);
#else
    (void)force_scalar;
#endif
    kernel_free(k);
}

#endif
