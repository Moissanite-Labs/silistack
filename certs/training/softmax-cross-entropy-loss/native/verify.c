#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))
enum { MAX_V = 65536, MAX_B = 4096, MAX_D = 31 };

struct row {
    int64_t peak, sum, grad[MAX_V];
};

struct batch {
    int64_t count, grad[MAX_D];
};

/* One reusable row and a small component-major reduction fixture. */
static int64_t logits[MAX_V], labels[MAX_B], values[MAX_D][MAX_B];
static struct row reference, actual;
static size_t ends[MAX_V];

static void require(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "native failure: %s\n", what);
        exit(EXIT_FAILURE);
    }
}

/* Exclusive end indices. Width zero selects nonuniform tiles. */
static size_t split(size_t n, size_t width)
{
    size_t k = 0, pos = 0;
    while (pos < n) {
        pos += width ? width : 1 + (k * 17 + 3) % 43;
        ends[k++] = pos < n ? pos : n;
    }
    return k;
}

static void stream(const struct kernels *op, size_t tiles, int64_t target,
                   struct row *out)
{
    int64_t peak = -RANGE, sum = 0;
    size_t start = 0;
    for (size_t k = 0; k < tiles; ++k) {
        size_t width = ends[k] - start;
        int64_t m = op->maximum(logits + start, width);
        int64_t s = op->partition(logits + start, width, m);
        int64_t next = peak > m ? peak : m;
        /* Both right shifts are exact: SCALE + z - next >= 0. */
        sum = (sum >> (next - peak)) + (s >> (next - m));
        peak = next;
        start = ends[k];
    }
    out->peak = peak;
    out->sum = sum;
    if (target == IGNORE)
        return;
    start = 0;
    for (size_t k = 0; k < tiles; ++k) {
        op->gradient(logits + start, ends[k] - start, peak, sum,
                     target - (int64_t)start, out->grad + start);
        start = ends[k];
    }
}

/* Independent dense oracle: first sum unshifted weights in units of 2^-12.
 * Only then convert to the common scale and subtract a single target term. */
static void dense(size_t n, int64_t target, int repeats)
{
    int64_t peak = logits[0], raw = 0;
    for (size_t i = 0; i < n; ++i) {
        if (logits[i] > peak)
            peak = logits[i];
        reference.grad[i] = INT64_C(1) << (RANGE + logits[i]);
        raw += reference.grad[i];
    }
    int64_t factor = INT64_C(1) << (RANGE - peak);
    reference.peak = peak;
    reference.sum = raw * factor;
    if (target != IGNORE)
        reference.grad[target] -= raw;
    for (size_t i = 0; i < n; ++i)
        reference.grad[i] *= target == IGNORE ? 0 : factor * repeats;
}

static int equal_row(size_t n)
{
    return actual.peak == reference.peak && actual.sum == reference.sum &&
           memcmp(actual.grad, reference.grad, n * sizeof(int64_t)) == 0;
}

/* Exactly one common denominator Z for every token. The mean is represented
 * by (grad, Z * count) and is undefined for zero count. Never divide locally. */
static struct batch reduce(const struct kernels *op, size_t tiles, size_t d)
{
    struct batch result = {0};
    size_t start = 0;
    for (size_t k = 0; k < tiles; ++k) {
        size_t width = ends[k] - start;
        result.count += op->masked(labels + start, NULL, width);
        for (size_t j = 0; j < d; ++j)
            result.grad[j] += op->masked(labels + start, values[j] + start, width);
        start = ends[k];
    }
    return result;
}

static int equal_batch(struct batch a, struct batch b, size_t d)
{
    return a.count == b.count && memcmp(a.grad, b.grad, d * sizeof(int64_t)) == 0;
}

static uint32_t seed;

static uint32_t draw(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

/* Permute and translate one vocabulary per token. Build the expected sum
 * from the base weights, never by summing the reduction input. Masked
 * entries still carry candidate gradients to expose accidental inclusion. */
static struct batch fixture(size_t n, size_t d, int mask)
{
    int64_t base[MAX_D], peak = -RANGE, raw = 0;
    struct batch expected = {0};
    for (size_t j = 0; j < d; ++j) {
        base[j] = (int64_t)(draw() % 19) - 9;
        if (base[j] > peak)
            peak = base[j];
        raw += INT64_C(1) << (RANGE + base[j]);
    }
    int64_t factor = INT64_C(1) << (RANGE - peak);
    for (size_t i = 0; i < n; ++i) {
        size_t target = draw() % d;
        int live = mask == 0 || (mask == 2 && draw() % 3 != 0)
                   || (mask == 3 && i == n - 1);
        labels[i] = live ? (int64_t)target : IGNORE;
        int64_t shift = (int64_t)(i % 7) - 3, top = -RANGE;
        for (size_t j = 0; j < d; ++j) {
            logits[j] = base[(j + i) % d] + shift;
            if (logits[j] > top)
                top = logits[j];
        }
        int64_t z = 0;
        for (size_t j = 0; j < d; ++j) {
            values[j][i] = INT64_C(1) << (SCALE + logits[j] - top);
            z += values[j][i];
        }
        require(z == raw * factor, "common token denominator");
        values[target][i] -= z;
        if (live) {
            ++expected.count;
            for (size_t k = 0; k < d; ++k) {
                size_t j = (k + d - i % d) % d;
                expected.grad[j] += factor * (INT64_C(1) << (RANGE + base[k]));
            }
            expected.grad[target] -= raw * factor;
        }
    }
    return expected;
}

static const size_t widths[] = {0, 1, 3, 4, 7, 8, 9, 13, 67, 257, MAX_V};

static size_t check_rows(const struct kernels *op)
{
    const size_t sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                            15, 16, 17, 18, 19, 23, 31, 33, 67, 97, 131, 257,
                            509, 4093, 8191, MAX_V - 1, MAX_V};
    size_t cases = 0;
    for (size_t s = 0; s < LENGTH(sizes); ++s) {
        size_t n = sizes[s];
        int64_t targets[] = {IGNORE, 0, (int64_t)n / 2, (int64_t)n - 1};
        for (int pattern = 0; pattern < 4; ++pattern) {
            for (size_t i = 0; i < n; ++i) {
                switch (pattern) {
                case 0: logits[i] = -RANGE; break;
                case 1: logits[i] = i == n - 1 ? RANGE : -RANGE; break;
                case 2: logits[i] = RANGE - (int64_t)(i % (SCALE + 1)); break;
                default: logits[i] = (int64_t)(draw() % (SCALE + 1)) - RANGE;
                }
            }
            for (size_t t = 0; t < LENGTH(targets); ++t) {
                dense(n, targets[t], 1);
                for (size_t w = 0; w < LENGTH(widths); ++w) {
                    memset(actual.grad, 0, n * sizeof(int64_t));
                    if (n < MAX_V)
                        actual.grad[n] = INT64_C(37);
                    stream(op, split(n, widths[w]), targets[t], &actual);
                    require(n == MAX_V || actual.grad[n] == 37, "gradient tail overwrite");
                    require(equal_row(n), "dense vs tiled");
                    ++cases;
                }
            }
        }
    }
    return cases;
}

static size_t check_batches(const struct kernels *op)
{
    const size_t sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 31,
                            97, 131, 251, 4093, MAX_B};
    const size_t dimensions[] = {1, 3, 5, 8, 17, MAX_D};
    size_t cases = 0;
    for (size_t s = 0; s < LENGTH(sizes); ++s) {
        size_t n = sizes[s];
        for (size_t j = 0; j < LENGTH(dimensions); ++j) {
            size_t d = dimensions[j];
            for (int mask = 0; mask < 4; ++mask) {
                struct batch want = fixture(n, d, mask);
                struct batch full = reduce(op, split(n, n), d);
                require(equal_batch(want, full, d), "full batch vs base weights");
                for (size_t w = 0; w < LENGTH(widths); ++w) {
                    struct batch accumulated = reduce(op, split(n, widths[w]), d);
                    require(equal_batch(full, accumulated, d), "microbatch vs full");
                    ++cases;
                }
            }
        }
    }
    return cases;
}

static size_t mutations(const struct kernels *op)
{
    enum { N = 37, D = 7, TARGET = 12 };
    size_t killed = 0;
    for (int i = 0; i < N; ++i)
        logits[i] = i % 17 - 8;
    dense(N, TARGET, 2);
    size_t tiles = split(N, 13);
    for (int fault = 0; fault < 6; ++fault) {
        memset(actual.grad, 0, N * sizeof(int64_t));
        stream(op, tiles, TARGET, &actual);
        stream(op, tiles, TARGET, &actual);
        stream(op, tiles, IGNORE, &actual);
        require(equal_row(N), "row mutation control");
        switch (fault) {
        case 0: --actual.peak; break;
        case 1: actual.sum ^= 1; break;
        case 2: actual.grad[TARGET] += actual.sum; break;
        case 3: ++actual.grad[0]; --actual.grad[N - 1]; break;
        case 4:
            memset(actual.grad, 0, N * sizeof(int64_t));
            stream(op, tiles, TARGET, &actual);
            stream(op, tiles, TARGET + 1, &actual);
            break;
        case 5: actual.grad[N - 1] = 0; break;
        }
        require(!equal_row(N), "undetected row corruption");
        ++killed;
    }
    for (int fault = 0; fault < 5; ++fault) {
        struct batch want = fixture(N, D, fault == 4 ? 1 : 3);
        struct batch got = reduce(op, tiles, D);
        require(equal_batch(want, got, D), "batch mutation control");
        switch (fault) {
        case 0: got.count = N; break;
        case 1: ++got.grad[0]; --got.grad[D - 1]; break;
        case 2: labels[0] = 0; got = reduce(op, tiles, D); break;
        case 3: got = reduce(op, tiles - 1, D); break;
        case 4: got.count = 1; break;
        }
        require(!equal_batch(want, got, D), "undetected batch corruption");
        ++killed;
    }
    return killed;
}

enum { TRIALS = 9, V = 8191, B = 4093, D = 17, TILE = 257 };

static int compare_time(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Time only the kernels plus tile scheduling. Rotate the first engine and
 * check each trial's final output against the independent arithmetic. */
static void benchmark(const struct kernels *engines[], size_t count, int batch)
{
    const int repeats = batch ? 64 : 512;
    double times[MAX_ENGINES][TRIALS];
    struct batch want = {0};
    if (batch) {
        want = fixture(B, D, 2);
    } else {
        for (size_t i = 0; i < V; ++i)
            logits[i] = (int64_t)(draw() % (SCALE + 1)) - RANGE;
        dense(V, V / 2, repeats);
    }
    size_t tiles = split(batch ? B : V, TILE);
    for (int trial = -1; trial < TRIALS; ++trial) {
        for (size_t j = 0; j < count; ++j) {
            size_t i = (j + (size_t)(trial + 1)) % count;
            struct batch result = {0};
            memset(actual.grad, 0, V * sizeof(int64_t));
            clock_t start = clock();
            if (batch) {
                for (int r = 0; r < repeats; ++r)
                    result = reduce(engines[i], tiles, D);
            } else {
                for (int r = 0; r < repeats; ++r)
                    stream(engines[i], tiles, V / 2, &actual);
            }
            clock_t stop = clock();
            require(start != (clock_t)-1 && stop > start, "CPU timer resolution");
            require(batch ? equal_batch(result, want, D) : equal_row(V), "benchmark output");
            if (trial >= 0)
                times[i][trial] = (double)(stop - start) * 1e9 / CLOCKS_PER_SEC / repeats;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        qsort(times[i], TRIALS, sizeof(double), compare_time);
        double median = times[i][TRIALS / 2];
        printf("bench %s %s median_ns=%.1f speedup=%.2fx\n",
               batch ? "mask" : "vocab", engines[i]->name,
               median, times[0][TRIALS / 2] / median);
    }
}

int main(int argc, char **argv)
{
    const struct kernels *engines[MAX_ENGINES];
    size_t count = available(engines);
    if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        seed = 113;
        benchmark(engines, count, 0);
        benchmark(engines, count, 1);
        return EXIT_SUCCESS;
    }
    if (argc != 1) {
        fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return EXIT_FAILURE;
    }
    printf("native dispatch=%s\n", engines[count - 1]->name);
    for (size_t i = 0; i < count; ++i) {
        seed = 79;
        size_t rows = check_rows(engines[i]);
        size_t batches = check_batches(engines[i]);
        size_t killed = mutations(engines[i]);
        printf("native %s rows=%zu batches=%zu differing_bits=0 mutations=%zu PASS\n",
               engines[i]->name, rows, batches, killed);
    }
    return EXIT_SUCCESS;
}
