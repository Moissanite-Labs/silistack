#include "engine.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static Batch batch;
static Results reference, actual;

static void check(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "native verification failed (%s)\n", message);
        exit(EXIT_FAILURE);
    }
}

/* Fixed input stream. The first three rows cover all-depth ties, a gain
 * outside signed 32 bits, both signs of bias, disjoint and equal supports. */
static uint32_t draw(void)
{
    static uint32_t state = 1729;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void generate(void)
{
    static const int64_t edges[][INPUTS] = {
        {16,16,16,16,16,16, 16,8,8,   8,8,0,0, 0,8,8,0, 8,16,0},
        { 0, 0, 0, 0, 0, 0,  0,16,16, 0,0,0,16, 0,0,16,0, 8,0,16},
        {16,16,16,16,16,16, 16,1,0,   4,4,4,4, 4,4,4,4, 0,0,0}
    };
    size_t i = 0;
    for (; i < sizeof(edges) / sizeof(edges[0]); ++i)
        for (int j = 0; j < INPUTS; ++j)
            batch.col[j][i] = edges[i][j];
    for (; i < COUNT; ++i) {
        for (int j = 0; j < INPUTS; ++j)
            if (j < P || j > Q + V - 1)
                batch.col[j][i] = j == HEAD ? 1 + draw() % D : draw() % (D + 1);
        for (int n = 0; n < D; ++n) {
            ++batch.col[P + draw() % V][i];
            ++batch.col[Q + draw() % V][i];
        }
    }
}

static int valid(size_t i)
{
    for (int j = 0; j < INPUTS; ++j)
        if (batch.col[j][i] < 0 || batch.col[j][i] > D)
            return 0;
    int64_t p = 0, q = 0;
    for (int x = 0; x < V; ++x) {
        p += batch.col[P + x][i];
        q += batch.col[Q + x][i];
    }
    return batch.col[HEAD][i] > 0 && p == D && q == D;
}

/* Enumerate first-failure bins, including complete survival, on a common
 * D^depth grid. No survival-sum recurrence is used by this oracle. */
static int64_t histogram(size_t i, int depth, int uniform)
{
    int64_t total = 0, emitted = 0;
    for (int m = 0; m <= depth; ++m) {
        int64_t ways = 1;
        for (int j = 0; j < depth; ++j) {
            int64_t a = batch.col[uniform ? ALPHA : RATE + j][i];
            ways *= j < m ? a : (j == m ? D - a : D);
        }
        total += ways;
        emitted += (m + 1) * ways;
    }
    check(total == (INT64_C(1) << (4 * depth)), "histogram mass");
    return emitted;
}

static void oracle(size_t i)
{
    check(valid(i), "input domain");
    int64_t h = histogram(i, K, 0);
    int64_t cost = batch.col[HEAD][i] + batch.col[KV][i];
    reference.col[HETERO][i] = h;
    reference.col[GAIN][i] = D * (h - DEN) - K * cost * DEN;
    int64_t prev = 1, best = DEN, best_cost = D, best_k = 0;
    for (int k = 1; k <= K; ++k) {
        int64_t u = histogram(i, k, 1), t = D + k * cost;
        reference.col[MARGIN + k - 1][i] = u * (t - cost) - D * prev * t;
        /* Scale all candidates to D^K and compare to the incumbent. */
        int64_t candidate = u << (4 * (K - k));
        if (candidate * best_cost > best * t) {
            best = candidate;
            best_cost = t;
            best_k = k;
        }
        prev = u;
    }
    reference.col[UNIFORM][i] = prev;
    reference.col[OPTIMUM][i] = best_k;

    int64_t l1 = 0;
    for (int x = 0; x < V; ++x) {
        int64_t p = batch.col[P + x][i], q = batch.col[Q + x][i];
        int64_t delta = llabs(p - q);
        l1 += delta;
        int64_t a = (p + q - delta) / 2;
        reference.col[ACCEPTED + x][i] = a;
        reference.col[EXCESS + x][i] = p - a;
    }
    reference.col[OVERLAP][i] = D - l1 / 2;
    reference.col[RESIDUAL][i] = l1 / 2;

    /* Enumerate the four Markov paths, then subtract the independent
     * expectation using the observed marginals. */
    int64_t f = batch.col[FIRST][i], b = batch.col[AFTER_YES][i], d = batch.col[AFTER_NO][i];
    int64_t yy = f * b, yn = f * (D - b), ny = (D - f) * d, nn = (D - f) * (D - d);
    int64_t truth = D * (3 * yy + 2 * yn + ny + nn);
    int64_t independent = D * D * (D + f) + f * (yy + ny);
    reference.col[BIAS][i] = truth - independent;
}

static size_t differing_bits(size_t first, size_t end)
{
    size_t count = 0;
    for (int j = 0; j < OUTPUTS; ++j) {
        for (size_t i = first; i < end; ++i) {
            uint64_t diff = (uint64_t)reference.col[j][i] ^ (uint64_t)actual.col[j][i];
            for (; diff; diff &= diff - 1)
                ++count;
        }
    }
    return count;
}

static void verify(Kernel run)
{
    /* Poison both results and the guard beyond the requested prefix. */
    for (size_t n = 0; n <= 16; ++n) {
        for (int j = 0; j < OUTPUTS; ++j)
            for (size_t i = 0; i <= 16; ++i)
                actual.col[j][i] = INT64_MIN;
        run(&batch, &actual, n);
        check(!differing_bits(0, n), "short batch");
        for (int j = 0; j < OUTPUTS; ++j)
            check(actual.col[j][n] == INT64_MIN, "tail overwrite");
    }
    memset(&actual, 0xa5, sizeof(actual));
    run(&batch, &actual, COUNT);
    check(!differing_bits(0, COUNT), "full batch");
    for (size_t i = 0; i < COUNT; ++i) {
        check(actual.col[OVERLAP][i] + actual.col[RESIDUAL][i] == D, "total mass");
        for (int x = 0; x < V; ++x)
            check(actual.col[ACCEPTED + x][i] + actual.col[EXCESS + x][i] ==
                  batch.col[P + x][i], "token mass");
    }
}

static size_t corrupt_inputs(void)
{
    size_t killed = 0;
    for (int j = 0; j < INPUTS; ++j) {
        int64_t old = batch.col[j][0];
        batch.col[j][0] = D + 1;
        check(!valid(0), "overflowing input escaped");
        batch.col[j][0] = -1;
        check(!valid(0), "negative input escaped");
        batch.col[j][0] = old;
        killed += 2;
    }
    const int fields[] = {HEAD, P, Q + 1};
    for (size_t j = 0; j < sizeof(fields) / sizeof(fields[0]); ++j) {
        int64_t *x = &batch.col[fields[j]][0], old = *x;
        *x = 0;
        check(!valid(0), "zero head cost or incomplete simplex escaped");
        *x = old;
        ++killed;
    }
    return killed;
}

static size_t corrupt_outputs(void)
{
    size_t killed = 0;
    for (int j = 0; j < OUTPUTS; ++j) {
        for (size_t i = 0; i < COUNT; i += COUNT - 1) {
            for (int bit = 0; bit < 64; ++bit) {
                int64_t mask = bit == 63 ? INT64_MIN : INT64_C(1) << bit;
                actual.col[j][i] ^= mask;
                check(differing_bits(i, i + 1) == 1, "undetected bit flip");
                actual.col[j][i] ^= mask;
                ++killed;
            }
        }
    }
    /* Deliberate semantic errors on the first fixture. */
    const struct { int col; int64_t wrong; } faults[] = {
        {HETERO, actual.col[HETERO][0] - DEN},                    /* no bonus */
        {UNIFORM, DEN},                                         /* no drafts */
        {MARGIN, D * batch.col[ALPHA][0]},                       /* free head */
        {OPTIMUM, K},                                           /* last tie */
        {GAIN, D * (actual.col[HETERO][0] - DEN)},                /* free KV and heads */
        {RESIDUAL, D},                                          /* no overlap */
        {EXCESS, batch.col[P][0] * actual.col[RESIDUAL][0] / D}, /* resample p */
        {BIAS, 0}                                               /* independence */
    };
    for (size_t j = 0; j < sizeof(faults) / sizeof(faults[0]); ++j) {
        int64_t *x = &actual.col[faults[j].col][0], old = *x;
        *x = faults[j].wrong;
        check(differing_bits(0, 1) > 0, "semantic fault escaped");
        *x = old;
        ++killed;
    }
    return killed;
}

static void dump(void)
{
    for (size_t i = 0; i < COUNT; ++i) {
        for (int j = 0; j < INPUTS; ++j)
            printf("%" PRId64 " ", batch.col[j][i]);
        for (int j = 0; j < OUTPUTS; ++j)
            printf("%" PRId64 "%c", actual.col[j][i], j + 1 == OUTPUTS ? '\n' : ' ');
    }
}

static double benchmark(Kernel run)
{
    enum { SAMPLES = 5, REPEATS = 1024 };
    double ns[SAMPLES];
    for (int j = 0; j < SAMPLES; ++j) {
        clock_t begin = clock();
        for (int r = 0; r < REPEATS; ++r)
            run(&batch, &actual, COUNT);
        clock_t end = clock();
        check(begin != (clock_t)-1 && end > begin, "timer resolution");
        check(!differing_bits(0, COUNT), "benchmark result");
        double value = 1e9 * (end - begin) / CLOCKS_PER_SEC / (REPEATS * COUNT);
        int pos = j;
        while (pos && ns[pos - 1] > value) {
            ns[pos] = ns[pos - 1];
            --pos;
        }
        ns[pos] = value;
    }
    return ns[SAMPLES / 2];
}

int main(int argc, char **argv)
{
    int output = argc == 2 && !strcmp(argv[1], "--dump");
    int bench = argc == 2 && !strcmp(argv[1], "--bench");
    if (argc != 1 && !output && !bench) {
        fputs("usage: verifier [--dump|--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    generate();
    for (size_t i = 0; i < COUNT; ++i)
        oracle(i);
    Engine engines[3];
    size_t n = detect(engines);
    size_t faults = corrupt_inputs();
    double baseline = 0;
    for (size_t j = 0; j < n; ++j) {
        verify(engines[j].run);
        faults += corrupt_outputs();
        if (output)
            continue;
        printf("%s cases=%d fields=%d differing_bits=0", engines[j].name, COUNT, OUTPUTS);
        if (bench) {
            double ns = benchmark(engines[j].run);
            if (!j)
                baseline = ns;
            printf(" median_ns/case=%.3f speedup=%.3fx", ns, baseline / ns);
        }
        putchar('\n');
    }
    if (output)
        dump();
    else
        printf("native PASS dispatch=%s mutations_killed=%zu\n", engines[n - 1].name, faults);
    return EXIT_SUCCESS;
}
