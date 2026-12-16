/* Single-thread CPU time. Compare the same warm, scrambled table on every ISA. */
#include "kv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { B = 16, M = 67, L = 1024, H = 4, D = 128, SAMPLES = 7 };
enum job { ATTENTION, COPY };

static uint32_t table[L / B];
static int8_t q8[H * D], k8[M * B * H * D], v8[M * B * H * D];
static int16_t q16[H * D], k16[M * B * H * D], v16[M * B * H * D];
static int64_t scores[L * H], out[H * D], ref_scores[L * H], ref_out[H * D];
static unsigned char dst[B * H * D * 2];

static void check(int ok)
{
    if (!ok) {
        fputs("benchmark check failed\n", stderr);
        exit(EXIT_FAILURE);
    }
}

static int word(void)
{
    static uint32_t state = UINT32_C(60121);
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    return (int)(state >> 16) - 32768;
}

static void setup(void)
{
    for (size_t i = 0; i < L / B; ++i)
        table[i] = (i * 31 + 11) % M;
    for (size_t i = 0; i < H * D; ++i) {
        q16[i] = (int16_t)word();
        q8[i] = (int8_t)(word() / 256);
    }
    for (size_t i = 0; i < M * B * H * D; ++i) {
        k16[i] = (int16_t)word();
        v16[i] = (int16_t)word();
        k8[i] = (int8_t)(word() / 256);
        v8[i] = (int8_t)(word() / 256);
    }
}

static double measure(enum job job, int bits, int isa)
{
    const void *q = bits == 8 ? (void *)q8 : (void *)q16;
    const void *k = bits == 8 ? (void *)k8 : (void *)k16;
    const void *v = bits == 8 ? (void *)v8 : (void *)v16;
    size_t bytes = B * H * D * (bits / 8);
    size_t reps = job == COPY ? 16384 : 8;
    double work = job == COPY ? (double)bytes : (double)(L * H * D);
    double rate[SAMPLES];

    /* Warm up, then collect seven samples, each at least 10 ms long. */
    for (int sample = -1; sample < SAMPLES; ) {
        clock_t begin = clock();
        if (job == COPY) {
            for (size_t i = 0; i < reps; ++i)
                check(!kv_copy(isa, dst, k, bytes));
        } else {
            for (size_t i = 0; i < reps; ++i)
                check(!kv_attention(isa, bits, B, M, L, H, D, table, q, k, v, scores, out));
        }
        clock_t end = clock();
        check(begin != (clock_t)-1 && end >= begin);
        if (job == COPY) {
            check(!memcmp(dst, k, bytes));
        } else {
            check(!memcmp(ref_out, out, sizeof out));
            check(!memcmp(ref_scores, scores, sizeof scores));
        }
        double seconds = (double)(end - begin) / CLOCKS_PER_SEC;
        if (seconds < 0.010) {
            check(reps <= SIZE_MAX / 2);
            reps *= 2;
            continue;
        }
        if (sample >= 0) {
            double r = work * reps / seconds * 1e-9;
            int i = sample;
            while (i && rate[i - 1] > r) {
                rate[i] = rate[i - 1];
                --i;
            }
            rate[i] = r;
        }
        ++sample;
    }
    return rate[SAMPLES / 2];
}

int main(void)
{
    const char *names[] = {"scalar", "avx2", "avx512f"};
    setup();
    printf("B=%d M=%d L=%d H=%d D=%d, median of %d CPU-time samples\n",
           B, M, L, H, D, SAMPLES);
    puts("width  path       attention (Gelem/s)   speedup   copy (GB/s)   speedup");
    for (int bits = 8; bits <= 16; bits += 8) {
        check(!kv_attention(KV_SCALAR, bits, B, M, L, H, D, table,
                            bits == 8 ? (void *)q8 : (void *)q16,
                            bits == 8 ? (void *)k8 : (void *)k16,
                            bits == 8 ? (void *)v8 : (void *)v16, ref_scores, ref_out));
        double base = 0, base_copy = 0;
        for (int isa = KV_SCALAR; isa <= KV_AVX512F; ++isa) {
            if (!kv_supported(isa))
                continue;
            double rate = measure(ATTENTION, bits, isa);
            double copy_rate = measure(COPY, bits, isa);
            if (isa == KV_SCALAR) {
                base = rate;
                base_copy = copy_rate;
            }
            printf("i%-4d  %-9s  %17.3f   %7.2fx   %11.3f   %6.2fx\n", bits, names[isa],
                   rate, rate / base, copy_rate, copy_rate / base_copy);
        }
    }
    return EXIT_SUCCESS;
}
