#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PATHS = 3, ROWS = 8192, EDGE = 257 };
static const struct kernels *const paths[PATHS] = {&scalar, &avx2, &avx512};

static uint32_t next_word(void)
{
    static uint32_t x = UINT32_C(0x71a9d3e5);
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static uint64_t results, differing_bits;
static unsigned rows;

static void compare(const struct kernels *impl, const char *operation, size_t n,
                    uint64_t actual, uint64_t expected)
{
    ++results;
    uint64_t difference = actual ^ expected;
    differing_bits += (unsigned)__builtin_popcountll(difference);
    if (difference) {
        fprintf(stderr, "%s %s mismatch on row %u (n=%zu, result %" PRIu64
                "): got %" PRIu64 ", expected %" PRIu64 ", XOR 0x%" PRIx64 "\n",
                impl->name, operation, rows, n, results, actual, expected, difference);
        exit(EXIT_FAILURE);
    }
}

static uint32_t total_mass(const uint32_t *w, size_t n)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i && w[i] > w[i - 1]) {
            fputs("unsorted input\n", stderr);
            exit(EXIT_FAILURE);
        }
        sum += w[i];
    }
    if (!sum || sum > UINT32_MAX) {
        fputs("invalid mass\n", stderr);
        exit(EXIT_FAILURE);
    }
    return (uint32_t)sum;
}

/* Count every qualifying token and every cumulative endpoint to the
 * left of the query. Cross multiplication avoids rounding the threshold. */
static void probe(const uint32_t *w, size_t n, uint32_t target,
                  uint32_t num, uint32_t den, size_t length)
{
    uint64_t sum = 0, retained = 0;
    size_t before = 0, kept = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += w[i];
        before += sum < target;
        kept += (uint64_t)w[i] * den >= (uint64_t)w[0] * num;
        if (i < length)
            retained += w[i];
    }
    for (unsigned p = 0; p < PATHS; ++p) {
        const struct kernels *impl = paths[p];
        compare(impl, "Top-p", n, impl->nucleus(w, n, target), before + 1);
        compare(impl, "Min-p", n, impl->min_p(w, n, num, den), kept);
        compare(impl, "mass", n, impl->mass(w, length), retained);
        compare(impl, "inverse CDF", n, impl->sample(w, n, target - 1), before);
    }
}

static void check_row(const uint32_t *w, size_t n, int exhaustive)
{
    ++rows;
    uint32_t total = total_mass(w, n);
    probe(w, n, 1, 1, UINT32_MAX, 0);
    probe(w, n, total, UINT32_MAX, UINT32_MAX, n);
    uint32_t target = 1 + next_word() % total;
    uint32_t num = 1 + next_word() % UINT32_MAX;
    probe(w, n, target, num, UINT32_MAX, n / 2);

    /* Test both sides of an exact cumulative endpoint and of a Min-p tie. */
    size_t positive = n;
    while (!w[positive - 1])
        --positive;
    size_t rank = next_word() % positive;
    uint32_t prefix = 0;
    for (size_t i = 0; i < positive; ++i) {
        prefix += w[i];
        if (exhaustive || i == rank) {
            probe(w, n, prefix, w[i], w[0], i + 1);
            probe(w, n, prefix + (prefix < total), w[i] + (w[i] < w[0]), w[0], i);
        }
    }
}

static void verify(void)
{
    uint32_t edge[EDGE];
    for (unsigned n = 1; n <= EDGE; ++n) {
        for (unsigned i = 0; i < n; ++i)
            edge[i] = 1;
        check_row(edge, n, 1);
        for (unsigned i = 0; i < n; ++i)
            edge[i] = UINT32_MAX / n;
        edge[0] += UINT32_MAX % n;
        check_row(edge, n, 1);
        memset(edge, 0, n * sizeof(*edge));
        edge[0] = UINT32_MAX;
        check_row(edge, n, 1);
    }

    for (unsigned row = 0; row < ROWS; ++row) {
        size_t n = 3 + row % 1024;
        size_t offset = row % 16;
        /* Vary alignment, ending exactly at the allocation boundary. */
        uint32_t *buf = malloc((n + offset) * sizeof(*buf));
        if (!buf) {
            fputs("allocation failed\n", stderr);
            exit(EXIT_FAILURE);
        }
        uint32_t *w = buf + offset;
        size_t positive = n > 10 ? n - next_word() % 8 : n;
        memset(w, 0, n * sizeof(*w));
        w[positive - 1] = 1;
        for (size_t i = positive - 1; i > 1; --i) {
            uint32_t step = next_word() & 255;
            w[i - 1] = w[i] + (step < 64 ? 0 : step);
        }
        /* The ratio of peak to least positive mass identifies the row. */
        const uint32_t peaks[] = {262144, UINT32_C(0x7fff0000), UINT32_C(0xf0000000)};
        w[0] = peaks[row % 3] + row;
        check_row(w, n, 0);
        free(buf);
    }
    printf("%u distributions (%d distinct generated + %d boundary cases), "
           "%" PRIu64 " results across scalar, AVX2 and AVX-512F, "
           "%" PRIu64 " differing bits\n",
           rows, ROWS, 3 * EDGE, results, differing_bits);
}

enum { VOCAB = 32768, QUERIES = 1024, TRIALS = 7 };
enum operation { NUCLEUS, MIN_P, MASS, SAMPLE, OPERATIONS };
struct query {
    uint32_t target, num, draw;
    size_t length;
};

static uint64_t batch(const struct kernels *impl, enum operation op,
                      const uint32_t *w, const struct query *q)
{
    uint64_t checksum = 0;
    for (unsigned i = 0; i < QUERIES; ++i) {
        switch (op) {
        case NUCLEUS: checksum += impl->nucleus(w, VOCAB, q[i].target); break;
        case MIN_P:   checksum += impl->min_p(w, VOCAB, q[i].num, w[0]); break;
        case MASS:    checksum += impl->mass(w, q[i].length); break;
        case SAMPLE:  checksum += impl->sample(w, VOCAB, q[i].draw); break;
        default: exit(EXIT_FAILURE);
        }
    }
    return checksum;
}

static int order(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void benchmark(void)
{
    static uint32_t w[VOCAB];
    static struct query q[QUERIES];
    for (unsigned i = 0; i < VOCAB; ++i)
        w[i] = (1u << 25) / (1024 + i);
    uint32_t total = total_mass(w, VOCAB);
    uint64_t expected[OPERATIONS] = {0};
    for (unsigned i = 0; i < QUERIES; ++i) {
        q[i].target = total - next_word() % (total / 5);
        q[i].num = w[next_word() % VOCAB];
        q[i].draw = next_word() % total;
        uint64_t sum = 0;
        for (size_t j = 0; j < VOCAB; ++j) {
            if (sum < q[i].target) {
                q[i].length = j + 1;
                expected[MASS] += w[j];
            }
            sum += w[j];
            expected[MIN_P] += w[j] >= q[i].num;
            expected[SAMPLE] += sum <= q[i].draw;
        }
        expected[NUCLEUS] += q[i].length;
    }

    /* Warm each path, then rotate the order in every timed round.
     * The aggregate is the median of the within-trial sums. */
    double times[OPERATIONS + 1][PATHS][TRIALS] = {0};
    for (unsigned t = 0; t <= TRIALS; ++t) {
        for (enum operation op = NUCLEUS; op < OPERATIONS; ++op) {
            for (unsigned r = 0; r < PATHS; ++r) {
                unsigned p = (t + r) % PATHS;
                clock_t start = clock();
                uint64_t checksum = batch(paths[p], op, w, q);
                clock_t stop = clock();
                compare(paths[p], "benchmark checksum", VOCAB, checksum, expected[op]);
                if (!t)
                    continue;
                if (start == (clock_t)-1 || stop <= start) {
                    fputs("insufficient CPU timer resolution\n", stderr);
                    exit(EXIT_FAILURE);
                }
                double ns = (double)(stop - start) * 1e9 / CLOCKS_PER_SEC / QUERIES;
                times[op][p][t - 1] = ns;
                times[OPERATIONS][p][t - 1] += ns;
            }
        }
    }
    const char *const names[] = {"Top-p", "Min-p", "mass", "inverse CDF", "combined"};
    printf("%d tokens, %d queries, %d-trial median CPU ns/query\n", VOCAB, QUERIES, TRIALS);
    puts("kernel             scalar        AVX2   speedup    AVX-512F   speedup");
    for (unsigned op = 0; op <= OPERATIONS; ++op) {
        double median[PATHS];
        for (unsigned p = 0; p < PATHS; ++p) {
            qsort(times[op][p], TRIALS, sizeof(double), order);
            median[p] = times[op][p][TRIALS / 2];
        }
        printf("%-13s %11.2f %11.2f %8.2fx %11.2f %8.2fx\n",
               names[op], median[0], median[1], median[0] / median[1],
               median[2], median[0] / median[2]);
    }
}

int main(int argc, char **argv)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("full verification requires AVX2 and AVX-512F\n", stderr);
        return EXIT_FAILURE;
    }
    if (argc == 1)
        verify();
    else if (argc == 2 && strcmp(argv[1], "--bench") == 0)
        benchmark();
    else {
        fputs("expected no options or --bench\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
