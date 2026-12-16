#include "api.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_ROWS = 1 << 20, TRIALS = 7, BLOCK = 16397 };

struct engine {
    const char *name;
    kernel *run;
    double times[TRIALS];
};

struct table {
    size_t n;
    int32_t *in, *ref, *out;
};

static void fail(const char *reason)
{
    fprintf(stderr, "%s\n", reason);
    exit(2);
}

static size_t engines(struct engine list[3])
{
    size_t count = 0;
    list[count++] = (struct engine){"scalar", scalar, {0}};
#if HAVE_X86
    if (__builtin_cpu_supports("avx2"))
        list[count++] = (struct engine){"avx2", avx2, {0}};
    if (__builtin_cpu_supports("avx512f"))
        list[count++] = (struct engine){"avx512f", avx512f, {0}};
#endif
    return count;
}

static int32_t *columns(size_t n, size_t fields)
{
    int32_t *p = malloc((n ? n : 1) * fields * sizeof(*p));
    if (!p)
        fail("allocation failure");
    return p;
}

static struct table allocate(size_t n)
{
    struct table t = {n, columns(n, INPUTS), columns(n, OUTPUTS), columns(n, OUTPUTS)};
    return t;
}

static void release(struct table t)
{
    free(t.in);
    free(t.ref);
    free(t.out);
}

/* Decode little-endian two's complement without an out-of-range cast. */
static int32_t decode(const unsigned char *p)
{
    int32_t hi = p[3] < 128 ? p[3] : p[3] - 256;
    return hi * 16777216 + p[2] * 65536 + p[1] * 256 + p[0];
}

static int valid(const int32_t *v)
{
    for (int i = 0; i < 2; ++i) {
        if (v[i] < 64 || v[i] > 128)
            return 0;
        if (v[i+2] < 0 || v[i+2] > 128 || v[i+2] % 32 != 0)
            return 0;
        if (v[i+6] < -32 || v[i+6] > 32)
            return 0;
    }
    return v[4] >= 0 && v[4] <= 64 && v[5] >= 0 && v[5] <= 128;
}

static struct table read_table(const char *path)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        fail("cannot open table");
    unsigned char header[12];
    if (fread(header, 1, sizeof header, file) != sizeof header ||
        memcmp(header, "BRIER001", 8) != 0)
        fail("invalid table header");
    int32_t count = decode(header + 8);
    if (count < 1 || count > MAX_ROWS)
        fail("invalid row count");

    struct table t = allocate((size_t)count);
    const char *error = NULL;
    for (size_t i = 0; i < t.n; ++i) {
        unsigned char row[4 * (INPUTS + OUTPUTS)];
        if (fread(row, 1, sizeof row, file) != sizeof row) {
            error = "invalid row length";
            break;
        }
        int32_t v[INPUTS];
        for (size_t j = 0; j < INPUTS; ++j)
            v[j] = decode(row + 4*j);
        if (!valid(v)) {
            error = "invalid input domain";
            break;
        }
        for (size_t j = 0; j < INPUTS; ++j)
            t.in[j*t.n + i] = v[j];
        for (size_t j = 0; j < OUTPUTS; ++j)
            t.ref[j*t.n + i] = decode(row + 4*(INPUTS + j));
    }
    if (!error && (fgetc(file) != EOF || ferror(file)))
        error = "invalid trailing data";
    if (fclose(file))
        error = "read failure";
    if (error) {
        release(t);
        fail(error);
    }
    return t;
}

static int matches(struct table t, const char *name)
{
    size_t words = t.n * OUTPUTS;
    if (memcmp(t.out, t.ref, words * sizeof(*t.out)) == 0)
        return 1;
    for (size_t i = 0; i < words; ++i) {
        if (t.ref[i] != t.out[i]) {
            fprintf(stderr, "%s mismatch row=%zu column=%zu expected=%" PRId32
                    " got=%" PRId32 "\n", name, i % t.n, i / t.n, t.ref[i], t.out[i]);
            break;
        }
    }
    return 0;
}

static int check(struct table t, const struct engine *list, size_t count)
{
    int all_match = 1;
    for (size_t k = 0; k < count; ++k) {
        /* A missed store must fail even if the previous engine was correct. */
        for (size_t i = 0; i < t.n * OUTPUTS; ++i)
            t.out[i] = ~t.ref[i];
        list[k].run(t.n, t.in, t.out);
        all_match &= matches(t, list[k].name);
    }
    return all_match;
}

static struct table prefix(struct table full, size_t n)
{
    struct table t = allocate(n);
    for (size_t j = 0; j < INPUTS; ++j)
        memcpy(t.in + j*n, full.in + j*full.n, n * sizeof(*t.in));
    for (size_t j = 0; j < OUTPUTS; ++j)
        memcpy(t.ref + j*n, full.ref + j*full.n, n * sizeof(*t.ref));
    return t;
}

static int check_tails(struct table full, const struct engine *list, size_t count)
{
    /* Repack each prefix into exact-size allocations. This also changes
       every column's alignment and places the last lane next to a redzone. */
    for (size_t n = 0; n <= 65 && n <= full.n; ++n) {
        struct table t = prefix(full, n);
        int ok = check(t, list, count);
        release(t);
        if (!ok)
            return 0;
    }
    return 1;
}

static int compare_time(const void *left, const void *right)
{
    double x = *(const double *)left, y = *(const double *)right;
    return (x > y) - (x < y);
}

static int benchmark(struct table t, struct engine *list, size_t count, int repeats)
{
    for (size_t trial = 0; trial < TRIALS; ++trial) {
        for (size_t slot = 0; slot < count; ++slot) {
            struct engine *e = &list[(trial + slot) % count];
            clock_t start = clock();
            for (int repeat = 0; repeat < repeats; ++repeat)
                e->run(t.n, t.in, t.out);
            clock_t stop = clock();
            if (start == (clock_t)-1 || stop == (clock_t)-1 || stop <= start)
                fail("insufficient CPU clock resolution");
            e->times[trial] = (double)(stop - start) / CLOCKS_PER_SEC / repeats;
            if (!matches(t, e->name))
                return 0;
        }
    }
    printf("CPU seconds per %zu rows, %d trials, %d passes per trial\n", t.n, TRIALS, repeats);
    for (size_t k = 0; k < count; ++k) {
        struct engine *e = &list[k];
        printf("%-8s", e->name);
        for (int i = 0; i < TRIALS; ++i)
            printf(" %.7f", e->times[i]);
        qsort(e->times, TRIALS, sizeof(double), compare_time);
        double median = e->times[TRIALS / 2];
        printf(" median=%.7f speedup=%.3fx\n", median, list[0].times[TRIALS / 2] / median);
    }
    return 1;
}

int main(int argc, char **argv)
{
    int timing = argc == 3 && strcmp(argv[2], "--bench") == 0;
    if (argc != 2 && !timing)
        fail("usage: verify table.bin [--bench]");
    struct engine list[3];
    size_t count = engines(list);
    struct table t = read_table(argv[1]);
    int ok = check(t, list, count) && check_tails(t, list, count);
    if (ok) {
        printf("rows=%zu outputs=%d prefixes=0..%zu differing_bits=0 engines=", t.n,
               OUTPUTS, t.n < 65 ? t.n : (size_t)65);
        for (size_t i = 0; i < count; ++i)
            printf("%s%s", i ? "," : "", list[i].name);
        putchar('\n');
        if (timing && t.n >= BLOCK) {
            struct table block = prefix(t, BLOCK);
            ok = check(block, list, count) && benchmark(block, list, count, 192);
            release(block);
        }
        if (timing && ok)
            ok = benchmark(t, list, count, 12);
    }
    release(t);
    return ok ? 0 : 1;
}
