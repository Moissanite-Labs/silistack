#define _POSIX_C_SOURCE 200809L
#include "flash_kv.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MS = 1000, N = 8192, D = 128, SAMPLES = 21 };
static float scores[N], data[N * D], query[D], scales[N * D / 32], out[N];
static unsigned char codes[N * D / 2];

static double now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        exit(2);
    return (double)t.tv_sec + 1e-9 * t.tv_nsec;
}

enum operation { ATT32, ATT64, HAD, DOT2, DOT4 };
static void run(enum operation op, int v, int n, int d)
{
    switch (op) {
    case ATT32:
    case ATT64:
        kv_attention(v, n, d, op == ATT32 ? 32 : 64, scores, data, out);
        break;
    case HAD:
        for (int i = 0; i < n; ++i)
            kv_fwht(v, d, data + i * d);
        break;
    default:
        kv_dot(v, n, d, op == DOT2 ? 2 : 4, query, scales, codes, out);
    }
}

static void reset_data(int n, int d)
{
    for (int j = 0; j < n * d; ++j)
        data[j] = (float)((j * 73 + (j >> 4)) % 211 - 105) / 32;
}

static double sample(enum operation op, int v, int n, int d)
{
    /* H^2 = d I. Limit consecutive transforms and reset outside the timer. */
    int reps = (8192 / n) * (128 / d);
    if (op == HAD && reps > 8)
        reps = 8;
    if (op == HAD)
        reset_data(n, d);
    const double start = now();
    for (int r = 0; r < reps; ++r)
        run(op, v, n, d);
    return (now() - start) * MS / reps;
}

static double median(double *a)
{
    for (int i = 1; i < SAMPLES; ++i)
        for (int j = i; j > 0 && a[j] < a[j-1]; --j) {
            double tmp = a[j];
            a[j] = a[j-1];
            a[j-1] = tmp;
        }
    return a[SAMPLES / 2];
}

int main(void)
{
    const char *label[] = {"att32", "att64", "fwht", "dot2", "dot4"};
    const int vec = kv_avx512();
    for (int i = 0; i < N; ++i)
        scores[i] = (float)((i * 47) % 173 - 86) / 16;
    for (int j = 0; j < D; ++j)
        query[j] = (float)((j * 23) % 41 - 20) / 16;
    puts("kernel,n,d,dispatch,bytes,scalar_ms,auto_ms,scalar_GBs,auto_GBs,speedup");
    for (int n = 1024; n <= N; n *= 2)
        for (int d = 64; d <= D; d *= 2)
            for (enum operation op = ATT32; op <= DOT4; ++op) {
                reset_data(n, d);
                int bytes = 4 * (n + n * d + d);
                if (op == HAD)
                    bytes = 8 * n * d;
                if (op == DOT2 || op == DOT4) {
                    int bits = op == DOT2 ? 2 : 4;
                    kv_pack(0, n, d, bits, data, scales, codes);
                    bytes = n * d * bits / 8 + 4 * (n * d / 32 + d + n);
                }
                double times[2][SAMPLES];
                for (int i = -1; i < SAMPLES; ++i)
                    for (int j = 0; j < 2; ++j) {
                        int k = (i + 1 + j) % 2;
                        double t = sample(op, k && vec, n, d);
                        if (i >= 0)
                            times[k][i] = t;
                    }
                double s = median(times[0]), a = median(times[1]);
                if (!(a > 0 && s > 0))
                    return 2;
                printf("%s,%d,%d,%s,%d,%.8f,%.8f,%.5f,%.5f,%.5f\n",
                       label[op], n, d, vec ? "avx512f" : "scalar", bytes,
                       s, a, bytes / (1e6 * s), bytes / (1e6 * a), s / a);
            }
    return 0;
}
