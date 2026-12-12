#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))

static const int sizes[] = {2, 3, 4, 5, 8, 16, 32};
static Attention inputs;
static Plans plans;
static Results results;

static void require(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "verification failed: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static void make_inputs(void)
{
    for (int k = 0; k < KEYS; ++k) {
        int v = (k * 25453 % 65536) - 32768;
        inputs.value[k] = v;
        /* Large opposite-signed sums stress the high halves of the lanes. */
        inputs.weight[k][0] = v < 0 ? 1024 : 1;
        inputs.weight[k][1] = v < 0 ? 1 : 1024;
        for (int r = 2; r < ROWS; ++r)
            inputs.weight[k][r] = 1 + (977 * k + 347 * r + 13 * k * r + k * k) % 1024;
    }
}

static Sums dense(int n)
{
    Sums expected = {0};
    for (int k = 0; k < n; ++k) {
        for (int r = 0; r < ROWS; ++r) {
            expected.num[r] += (int64_t)inputs.value[k] * inputs.weight[k][r];
            expected.den[r] += inputs.weight[k][r];
        }
    }
    return expected;
}

static int same_sums(const Sums *got, const Sums *ref)
{
    for (int r = 0; r < ROWS; ++r) {
        const int64_t a = got->num[r], b = got->den[r];
        if (a < -(INT64_C(1) << 36) || a > (INT64_C(1) << 36) ||
            b <= 0 || b > (INT64_C(1) << 21))
            return 0;
        if (a * ref->den[r] != b * ref->num[r])
            return 0;
        if (a != ref->num[r] || b != ref->den[r])
            return 0;
    }
    return 1;
}

static void rotation(int *order, int devices, int start)
{
    int id = start;
    for (int t = 0; t < devices; ++t) {
        order[t] = id;
        id = id == 0 ? devices - 1 : id - 1;
    }
}

static int valid_order(const int *order, int devices, int start)
{
    for (int t = 0; t < devices; ++t)
        if (order[t] != (start + devices - t) % devices)
            return 0;
    return 1;
}

static size_t check_attention(const Engine *engine)
{
    const int blocks[] = {1, 3, 8, 32, 64};
    size_t rows = 0;
    for (size_t i = 0; i < LENGTH(sizes); ++i) {
        const int devices = sizes[i];
        for (size_t j = 0; j < LENGTH(blocks); ++j) {
            const int b = blocks[j];
            const Sums expected = dense(devices * b);
            Sums canonical, ring;
            int order[MAX_P];
            for (int t = 0; t < devices; ++t)
                order[t] = t;
            memset(&canonical, 0xff, sizeof canonical);
            engine->accumulate(&inputs, order, devices, b, &canonical);
            require(same_sums(&canonical, &expected), "canonical order vs dense");
            for (int start = 0; start < devices; ++start) {
                rotation(order, devices, start);
                require(valid_order(order, devices, start), "ring trace");
                memset(&ring, 0xff, sizeof ring);
                engine->accumulate(&inputs, order, devices, b, &ring);
                require(same_sums(&ring, &canonical), "ring vs canonical");
                rows += ROWS;
            }
        }
    }
    return rows;
}

static size_t make_plans(void)
{
    const int widths[] = {2, 6, 14, 64, 128, 512, 1024, 65536, 1048576};
    size_t n = 0;
    for (size_t i = 0; i < LENGTH(sizes); ++i) {
        for (size_t j = 0; j < LENGTH(widths); ++j) {
            const int b = widths[j];
            for (int p = 0; p < sizes[i]; ++p) {
                /* Three cases straddle the threshold by one rate unit. */
                const int be = 1 << ((p + (int)j) % 3);
                const int factor = INT32_MAX / (2 * b + 1);
                const int scale = factor < 124961 ? factor : 124961;
                const int mid = 2 * b * scale;
                const int rates[] = {mid - 1, mid, mid + 1, 300000000, 600000000};
                for (size_t s = 0; s < LENGTH(rates); ++s) {
                    require(n < PLAN_CAPACITY, "plan capacity");
                    plans.devices[n] = sizes[i];
                    plans.rank[n] = p;
                    plans.block[n] = b;
                    plans.rate[n] = rates[s];
                    plans.bandwidth[n] = s < 3 ? be * scale : (s == 3 ? 200000 : 240000);
                    plans.bytes[n] = s < 3 ? be : (s == 3 ? 2 : 4);
                    ++n;
                }
            }
        }
    }
    return n;
}

static int64_t triangle(int64_t n)
{
    return n * (n + 1) / 2;
}

/* Subtract prefix counts for contiguous rows. Check paired rows against
   the global mean. Divide with ceiling to test overlap independently. */
static int valid_results(size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        const int64_t b = plans.block[i], p = plans.rank[i], devices = plans.devices[i];
        const int64_t work = triangle((p + 1) * b) - triangle(p * b);
        const int64_t total = triangle(devices * b);
        const int64_t cost = (int64_t)plans.bytes[i] * plans.rate[i];
        const int64_t slope = 2 * (int64_t)plans.bandwidth[i];
        const int64_t first = (cost + slope - 1) / slope;
        if (results.naive[i] != work || total % devices != 0 ||
            results.paired[i] != total / devices ||
            results.margin[i] != slope * b - cost ||
            results.overlaps[i] != (b >= first))
            return 0;
    }
    return 1;
}

static size_t check_mutations(const Engine *engine, size_t n)
{
    const Sums exact = dense(32);
    Sums got;
    int order[4];
    size_t killed = 0;
    rotation(order, 4, 1);
    require(valid_order(order, 4, 1), "control schedule");
    engine->accumulate(&inputs, order, 4, 8, &got);
    require(same_sums(&got, &exact), "control attention");

    order[0] = order[1];
    engine->accumulate(&inputs, order, 4, 8, &got);
    require(!valid_order(order, 4, 1) && !same_sums(&got, &exact), "duplicate block escaped");
    ++killed;
    rotation(order, 4, 1);
    inputs.value[0] += 1;
    engine->accumulate(&inputs, order, 4, 8, &got);
    inputs.value[0] -= 1;
    require(!same_sums(&got, &exact), "value fault escaped");
    ++killed;
    inputs.weight[0][3] += 1;
    engine->accumulate(&inputs, order, 4, 8, &got);
    inputs.weight[0][3] -= 1;
    require(!same_sums(&got, &exact), "weight fault escaped");
    ++killed;

    got = exact;
    got.num[0] ^= 1;
    require(!same_sums(&got, &exact), "numerator fault escaped");
    ++killed;
    got = exact;
    got.den[ROWS - 1] ^= 1;
    require(!same_sums(&got, &exact), "tail denominator fault escaped");
    ++killed;
    got = exact;
    got.num[1] *= 2;
    got.den[1] *= 2;
    require(!same_sums(&got, &exact), "rescaled pair escaped");
    ++killed;

    /* Each check starts from the last successful full plan evaluation. */
    int64_t *fields[] = {&results.naive[0], &results.paired[n - 1],
                         &results.margin[2], &results.overlaps[1]};
    for (size_t i = 0; i < LENGTH(fields); ++i) {
        *fields[i] ^= 1;
        require(!valid_results(n), "plan output fault escaped");
        *fields[i] ^= 1;
        ++killed;
    }
    plans.rank[0] += 1;
    engine->evaluate(&plans, n, &results);
    plans.rank[0] -= 1;
    require(!valid_results(n), "device fault escaped");
    ++killed;
    plans.rate[1] += 1;
    engine->evaluate(&plans, n, &results);
    plans.rate[1] -= 1;
    require(!valid_results(n), "boundary fault escaped");
    ++killed;
    engine->evaluate(&plans, n, &results);
    require(valid_results(n), "plan recovery");
    return killed;
}

static double seconds_since(clock_t start)
{
    const clock_t end = clock();
    require(start != (clock_t)-1 && end > start, "benchmark timer unavailable");
    return (double)(end - start) / CLOCKS_PER_SEC;
}

static void benchmark(const Engine *engines, size_t count, size_t n)
{
    enum { PASSES = 1024, SWEEPS = 8192 };
    uint64_t reference = 0;
    double base_ring = 0, base_plans = 0;
    int orders[MAX_P][MAX_P];
    for (int i = 0; i < MAX_P; ++i)
        rotation(orders[i], MAX_P, i);
    printf("benchmark CPU seconds, %d passes (%d x %d x %d), %d sweeps (%zu plans)\n",
           PASSES, MAX_P, MAX_B, ROWS, SWEEPS, n);
    for (size_t e = 0; e < count; ++e) {
        Sums sums;
        uint64_t checksum = 0;
        clock_t start = clock();
        for (size_t i = 0; i < PASSES; ++i) {
            engines[e].accumulate(&inputs, orders[i % MAX_P], MAX_P, MAX_B, &sums);
            checksum += (uint64_t)sums.num[i % ROWS] ^ (uint64_t)sums.den[i % ROWS];
        }
        const double ring = seconds_since(start);
        start = clock();
        for (size_t i = 0; i < SWEEPS; ++i) {
            engines[e].evaluate(&plans, n, &results);
            const size_t j = i % n;
            checksum += (uint64_t)results.naive[j] ^ (uint64_t)results.paired[j] ^
                        (uint64_t)results.margin[j] ^ (uint64_t)results.overlaps[j];
        }
        const double workload = seconds_since(start);
        if (e == 0) {
            reference = checksum;
            base_ring = ring;
            base_plans = workload;
        }
        require(reference == checksum, "benchmark checksum");
        printf("%-7s attention %.6f (%.3fx) work+overlap %.6f (%.3fx) checksum=%016" PRIx64 "\n",
               engines[e].name, ring, base_ring / ring, workload, base_plans / workload, checksum);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0)) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    Engine engines[MAX_ENGINES];
    const size_t count = dispatch(engines);
    make_inputs();
    const size_t n = make_plans();
    printf("native dispatch=%s engines=%zu\n", engines[count - 1].name, count);
    for (size_t i = 0; i < count; ++i) {
        const size_t rows = check_attention(&engines[i]);
        /* A previous engine must never supply a missing output lane. */
        memset(&results, 0xff, sizeof results);
        engines[i].evaluate(&plans, n, &results);
        require(valid_results(n), "work or overlap");
        const size_t killed = check_mutations(&engines[i], n);
        printf("%s PASS ring_rows=%zu plans=%zu differing_bits=0 mutations_rejected=%zu\n",
               engines[i].name, rows, n, killed);
    }
    if (argc == 2)
        benchmark(engines, count, n);
    return EXIT_SUCCESS;
}
