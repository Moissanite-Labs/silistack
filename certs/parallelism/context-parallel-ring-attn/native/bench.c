#define _POSIX_C_SOURCE 200809L

#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LANES = 512, REPEATS = 12288, SAMPLES = 9 };
enum Operation { MERGE, MASK, WORK, MARGIN, OPERATIONS };
static const char *const names[] = {"merge", "mask", "work", "margin"};

/* Each active column occupies 4 KiB. A single operation touches at most
 * seven columns, reused across all batches of a sample. */
_Alignas(64) static struct {
    int64_t num[LANES], z[LANES];
    int64_t q0[LANES], q1[LANES], k0[LANES], k1[LANES];
    int64_t p[LANES], rank[LANES], b[LANES];
    int64_t d[LANES], dkv[LANES], bytes[LANES], bw[LANES], rate[LANES];
} in;
_Alignas(64) static int64_t out[3][LANES], reference[3][LANES];

static void prepare(void)
{
    /* At most 12288 merges of magnitude <= 1024 * 100. The margin products
     * are bounded by 2 * 1024 * 512 * 500e9 and 128 * 4 * 300e12. */
    for (int i = 0; i < LANES; ++i) {
        in.z[i] = 1 + (73 * i) % 1024;
        in.num[i] = in.z[i] * ((37 * i) % 201 - 100);
        in.q0[i] = (3571 * i) % 8192;
        in.k0[i] = (293 * i) % 8192;
        in.q1[i] = in.q0[i] + 1 + (19 * i) % 2048;
        in.k1[i] = in.k0[i] + 1 + (29 * i) % 2048;
        in.p[i] = 2 + (47 * i) % 63;
        in.rank[i] = (13 * i) % in.p[i];
        in.b[i] = 2 * (1 + (61 * i) % 512);
        in.d[i] = 64 * (1 + i % 8);
        in.dkv[i] = 32 * (1 + (i / 2) % 4);
        in.bytes[i] = 2 + 2 * (i % 2);
        in.bw[i] = (200 + i % 301) * INT64_C(1000000000);
        in.rate[i] = (100 + i % 201) * INT64_C(1000000000000);
    }
}

static uint64_t now_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static void batch(enum Operation op, const Kernels *k, int repeats)
{
    switch (op) {
    case MERGE:
        for (int i = 0; i < repeats; ++i)
            k->merge(LANES, out[0], out[1], in.num, in.z);
        break;
    case MASK:
        for (int i = 0; i < repeats; ++i)
            k->mask(LANES, out[0], in.q0, in.q1, in.k0, in.k1);
        break;
    case WORK:
        for (int i = 0; i < repeats; ++i)
            k->work(LANES, out[0], out[1], out[2], in.p, in.rank, in.b);
        break;
    case MARGIN:
        for (int i = 0; i < repeats; ++i)
            k->margin(LANES, out[0], in.b, in.d, in.dkv, in.bytes, in.bw, in.rate);
        break;
    default:
        abort();
    }
}

static uint64_t checksum(void)
{
    uint64_t h = UINT64_C(14695981039346656037);
    for (int col = 0; col < 3; ++col)
        for (int i = 0; i < LANES; ++i)
            h = (h ^ (uint64_t)out[col][i]) * UINT64_C(1099511628211);
    return h;
}

static int compare(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(void)
{
    const Kernels *paths[] = {select_kernels("scalar"), select_kernels("avx2"),
                              select_kernels("avx512f")};
    enum { PATHS = sizeof paths / sizeof *paths };
    prepare();
    printf("bench lanes=%d batches=%d samples=%d median_ns_per_lane\n",
           LANES, REPEATS, SAMPLES);
    for (enum Operation op = MERGE; op < OPERATIONS; ++op) {
        uint64_t times[PATHS][SAMPLES];
        memset(out, 0, sizeof out);
        batch(op, paths[0], REPEATS);
        memcpy(reference, out, sizeof out);
        uint64_t expected = checksum();

        /* Rotate the first backend each round. Exclude warmup, clearing
         * and verification from each timed interval. */
        for (int s = 0; s < SAMPLES; ++s) {
            for (int j = 0; j < PATHS; ++j) {
                int i = (s + j) % PATHS;
                if (!paths[i])
                    continue;
                memset(out, 0, sizeof out);
                batch(op, paths[i], 256);
                memset(out, 0, sizeof out);
                uint64_t start = now_ns();
                batch(op, paths[i], REPEATS);
                times[i][s] = now_ns() - start;
                if (!times[i][s] || checksum() != expected ||
                    memcmp(reference, out, sizeof out) != 0) {
                    fprintf(stderr, "invalid sample %s %s %d\n", names[op], paths[i]->name, s);
                    return EXIT_FAILURE;
                }
            }
        }
        printf("%-6s checksum=%016" PRIx64, names[op], expected);
        for (int i = 0; i < PATHS; ++i) {
            if (!paths[i])
                continue;
            qsort(times[i], SAMPLES, sizeof times[i][0], compare);
            double median = (double)times[i][SAMPLES / 2];
            printf(" %s=%.3f", paths[i]->name, median / (LANES * REPEATS));
            if (i > 0)
                printf(" (%.2fx)", times[0][SAMPLES / 2] / median);
        }
        putchar('\n');
    }
    return EXIT_SUCCESS;
}
