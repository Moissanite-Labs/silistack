#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BLOCKS = 4096, MAX_T = 128, MAX_D = 512, MAX_G = 128 };
enum { BATCH = 32, PASSES = 128, TRIALS = 7 };

typedef struct {
    Block b;
    int32_t *logits, *outputs;
} Example;

typedef struct {
    const char *name;
    Kernel *key, *value;
} Backend;

static const Backend backends[] = {
    {"scalar", scalar_key, scalar_value},
    {"avx2", avx2_key, avx2_value},
    {"avx512f", avx512f_key, avx512f_value}
};
enum { BACKENDS = sizeof(backends) / sizeof(backends[0]) };

static void release(Example *e)
{
    free(e->b.q);
    free(e->b.weights);
    free(e->b.key_z);
    free(e->b.key_s);
    free(e->b.value_z);
    free(e->b.value_s);
    free(e->b.keys);
    free(e->b.values);
    free(e->logits);
    free(e->outputs);
}

static void *read_array(FILE *f, size_t count, size_t width)
{
    void *p = malloc(count * width);
    if (p && fread(p, width, count, f) != count) {
        free(p);
        return NULL;
    }
    return p;
}

static int in_range(const int32_t *p, size_t length, int32_t low, int32_t high)
{
    if (!p) return 0;
    for (size_t i = 0; i < length; ++i) {
        if (p[i] < low || p[i] > high) return 0;
    }
    return 1;
}

/* The file uses the native little-endian, two's-complement layout of
   the target. Validate dimensions before allocation. Bound every
   reconstruction by 16384 and every partial sum by 2^30 in magnitude. */
static int read_example(FILE *f, Example *e)
{
    Block *b = &e->b;
    uint32_t shape[3];
    if (fread(shape, sizeof(*shape), 3, f) != 3) return 0;
    const size_t t = b->tokens = shape[0];
    const size_t d = b->channels = shape[1];
    const size_t g = b->group = shape[2];
    if (!t || t > MAX_T || !d || d > MAX_D || !g || g > MAX_G) return 0;
    const size_t nk = ((t + g - 1) / g) * d;
    const size_t nv = t * ((d + g - 1) / g);
    const size_t packed = t * ((d + 3) / 4);
    b->q = read_array(f, d, sizeof(int32_t));
    b->weights = read_array(f, t, sizeof(int32_t));
    b->key_z = read_array(f, nk, sizeof(int32_t));
    b->key_s = read_array(f, nk, sizeof(int32_t));
    b->value_z = read_array(f, nv, sizeof(int32_t));
    b->value_s = read_array(f, nv, sizeof(int32_t));
    b->keys = read_array(f, packed, 1);
    b->values = read_array(f, packed, 1);
    e->logits = read_array(f, t, sizeof(int32_t));
    e->outputs = read_array(f, d, sizeof(int32_t));
    if (!b->keys || !b->values || !e->logits || !e->outputs ||
        !in_range(b->q, d, -127, 127) || !in_range(b->weights, t, 0, 65536) ||
        !in_range(b->key_z, nk, -4096, 4096) || !in_range(b->key_s, nk, 0, 4096) ||
        !in_range(b->value_z, nv, -4096, 4096) || !in_range(b->value_s, nv, 0, 4096)) {
        return 0;
    }
    int32_t total = 0;
    for (size_t i = 0; i < t; ++i) total += b->weights[i];
    return total == 65536;
}

static int compare(const char *backend, const char *kernel, size_t index,
                   const int32_t *got, const int32_t *expected, size_t length)
{
    for (size_t j = 0; j < length; ++j) {
        uint32_t delta = (uint32_t)got[j] ^ (uint32_t)expected[j];
        if (delta) {
            fprintf(stderr, "mismatch %s %s block=%zu index=%zu xor=%08" PRIx32 "\n",
                    backend, kernel, index, j, delta);
            return 0;
        }
    }
    return 1;
}

static int verify(const Example *e, size_t index)
{
    const Block *b = &e->b;
    int32_t logits[MAX_T], outputs[MAX_D];
    for (size_t i = 0; i < BACKENDS; ++i) {
        const Backend *impl = &backends[i];
        memset(logits, 0x7f, sizeof(logits));
        memset(outputs, 0x7f, sizeof(outputs));
        impl->key(b, logits);
        impl->value(b, outputs);
        if (!compare(impl->name, "key", index, logits, e->logits, b->tokens) ||
            !compare(impl->name, "value", index, outputs, e->outputs, b->channels)) {
            return 0;
        }
    }
    return 1;
}

enum Job { KEY, VALUE, BOTH };

/* One trial includes the packed reads, decoding, arithmetic and stores.
   Inputs are already in memory. Check the results outside the timer. */
static clock_t trial(const Backend *impl, enum Job job, const Example *batch)
{
    int32_t logits[BATCH][64], outputs[BATCH][128];
    clock_t start = clock();
    for (size_t pass = 0; pass < PASSES; ++pass) {
        for (size_t i = 0; i < BATCH; ++i) {
            if (job != VALUE) impl->key(&batch[i].b, logits[i]);
            if (job != KEY) impl->value(&batch[i].b, outputs[i]);
        }
    }
    clock_t end = clock();
    if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start) {
        fputs("invalid CPU timer reading\n", stderr);
        exit(EXIT_FAILURE);
    }
    for (size_t i = 0; i < BATCH; ++i) {
        if ((job != VALUE && !compare(impl->name, "key", i, logits[i], batch[i].logits, 64)) ||
            (job != KEY && !compare(impl->name, "value", i, outputs[i], batch[i].outputs, 128))) {
            exit(EXIT_FAILURE);
        }
    }
    return end - start;
}

static int by_ticks(const void *a, const void *b)
{
    clock_t x = *(const clock_t *)a, y = *(const clock_t *)b;
    return (x > y) - (x < y);
}

static void benchmark(const Example *batch)
{
    for (size_t i = 0; i < BATCH; ++i) {
        const Block *b = &batch[i].b;
        if (b->tokens != 64 || b->channels != 128 || b->group != 32) {
            fputs("unexpected benchmark shape\n", stderr);
            exit(EXIT_FAILURE);
        }
    }
    printf("CPU medians, %d trials of %d passes over %d blocks (T=64 D=128 G=32)\n",
           TRIALS, PASSES, BATCH);
    static const char *const names[] = {"key", "value", "both"};
    for (enum Job job = KEY; job <= BOTH; ++job) {
        clock_t times[BACKENDS][TRIALS];
        for (size_t rep = 0; rep < TRIALS; ++rep) {
            for (size_t slot = 0; slot < BACKENDS; ++slot) {
                size_t i = (rep + slot) % BACKENDS;
                times[i][rep] = trial(&backends[i], job, batch);
            }
        }
        for (size_t i = 0; i < BACKENDS; ++i) {
            qsort(times[i], TRIALS, sizeof(clock_t), by_ticks);
            double median = (double)times[i][TRIALS / 2];
            printf("%-6s %-7s %8.3f ms  %5.2fx\n", names[job], backends[i].name,
                   1000.0 * median / CLOCKS_PER_SEC, (double)times[0][TRIALS / 2] / median);
        }
    }
}

int main(int argc, char **argv)
{
    if (argc != 3 || (strcmp(argv[1], "verify") && strcmp(argv[1], "bench"))) {
        fputs("usage: runner {verify|bench} blocks.bin\n", stderr);
        return EXIT_FAILURE;
    }
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("full verification requires AVX2 and AVX-512F\n", stderr);
        return EXIT_FAILURE;
    }
    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        perror("opening blocks");
        return EXIT_FAILURE;
    }
    uint32_t count;
    if (fread(&count, sizeof(count), 1, f) != 1 || count != BLOCKS) {
        fputs("invalid block count\n", stderr);
        fclose(f);
        return EXIT_FAILURE;
    }
    Example batch[BATCH] = {0};
    int status = EXIT_FAILURE;
    size_t words = 0;
    for (size_t i = 0; i < count; ++i) {
        Example extra = {0};
        Example *e = i < BATCH ? &batch[i] : &extra;
        int read_ok = read_example(f, e);
        if (!read_ok) fprintf(stderr, "invalid block %zu\n", i);
        int matches = read_ok && verify(e, i);
        words += e->b.tokens + e->b.channels;
        if (i >= BATCH) release(e);
        if (!matches) {
            if (read_ok) status = 2;
            goto done;
        }
    }
    if (fgetc(f) != EOF || ferror(f)) {
        fputs("malformed block stream\n", stderr);
        goto done;
    }
    printf("scalar, avx2, avx512f vs oracle: %" PRIu32 " blocks, %zu bits per path, 0 differing bits\n",
           count, words * 32);
    if (strcmp(argv[1], "bench") == 0) benchmark(batch);
    status = EXIT_SUCCESS;
done:
    for (size_t i = 0; i < BATCH; ++i) release(&batch[i]);
    fclose(f);
    return status;
}
