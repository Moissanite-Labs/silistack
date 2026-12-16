#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine.h"

static Batch batch;
static Certificate reference, actual;
static Row faults;

/* Each group sweeps c=1,...,n. In group 0 the last score displaces
   exactly one earlier, strictly positive score whenever c<n.
   Group 1 tests ties, group 2 exercises high words and both signs,
   and group 3 uses a unit block so extreme scores cannot overflow.
   Otherwise |r| < 2^35, x <= 4, 1+sum(x) <= 261. */
static void generate(int n)
{
    static const int64_t edge[] = {
        INT64_MIN, INT64_MAX, 0, -1, INT64_MAX - 1, INT64_MIN + 1
    };
    for (int k = 0; k < WIDTH; ++k) {
        int group = k / n % 4;
        batch.capacity[k] = 1 + k % n;
        batch.d[k] = 1 + (k * 1009 % 65536);
        batch.ff[k] = 1 + (k * 4051 % 262144);
        for (int i = 0; i < n; ++i) {
            int64_t r;
            switch (group) {
            case 0: r = i == n - 1 ? -1 : 2 * (i + 1); break;
            case 1: r = 1; break;
            case 2: r = ((i * 7 + k) % 11 - 5) * INT64_C(4294967311); break;
            default: r = edge[(i + k) % 6]; break;
            }
            batch.x[i][k] = group == 3 ? 0 : (i + 3 * k) % 5;
            batch.score[0][i][k] = r;
            batch.score[1][i][k] = r;
        }
        batch.score[1][n - 1][k] = 2 * n + 1;
    }
}

/* Independent oracle. Stable insertion sort gives the selected indices.
   Recompute both causal sums from scratch at each routed position. */
static void oracle(int n)
{
    memset(&reference, 0, sizeof reference);
    for (int k = 0; k < WIDTH; ++k) {
        int64_t c = batch.capacity[k], d = batch.d[k], ff = batch.ff[k];
        reference.dense[k] = 4 * n * d * ff + 4 * n * n * d;
        reference.routed[k] = 4 * c * d * ff + 4 * c * c * d;
        for (int s = 0; s < 2; ++s) {
            int order[LIMIT];
            for (int i = 0; i < n; ++i) {
                int j = i;
                while (j > 0 && batch.score[s][order[j - 1]][k] < batch.score[s][i][k]) {
                    order[j] = order[j - 1];
                    --j;
                }
                order[j] = i;
            }
            for (int i = 0; i < c; ++i)
                reference.mask[s][order[i]][k] = 1;

            for (int i = 0; i < n; ++i) {
                int64_t r = batch.score[s][i][k], x = batch.x[i][k];
                int64_t y = x, z = x;
                if (reference.mask[s][i][k]) {
                    y += r;
                    for (int h = 0; h < c; ++h)
                        if (order[h] <= i)
                            y += r * batch.x[order[h]][k];
                }
                if (r > 0) {
                    reference.active[s][i][k] = 1;
                    z += r;
                    for (int j = 0; j <= i; ++j)
                        if (batch.score[s][j][k] > 0)
                            z += r * batch.x[j][k];
                }
                reference.out[s][i][k] = y;
                reference.causal[s][i][k] = z;
                if (s && i < n - 1) {
                    reference.flips[k] += reference.mask[0][i][k] != reference.mask[1][i][k];
                    reference.leaks[k] += reference.out[0][i][k] != reference.out[1][i][k];
                }
            }
        }
    }
}

static void check(Backend path, int n)
{
    memset(&actual, 0, sizeof actual);
    memset(faults, -1, sizeof faults);
    path.run(n, &batch, &reference, &actual, faults);
    for (int k = 0; k < WIDTH; ++k) {
        if (faults[k]) {
            fprintf(stderr, "%s failed n=%d lane=%d faults=%" PRId64 "\n",
                    path.name, n, k, faults[k]);
            exit(EXIT_FAILURE);
        }
    }
    if (memcmp(&reference, &actual, sizeof reference)) {
        fprintf(stderr, "%s bit mismatch n=%d\n", path.name, n);
        exit(EXIT_FAILURE);
    }
}

/* Inject one corruption at a time. Require exactly the expected syndromes,
   and require every unrelated lane to stay clean. */
static int mutate(Backend path)
{
    const int n = 9;
    generate(n);
    oracle(n);
    struct Mutation {
        const char *name;
        int lane;
        int64_t *field, replacement;
        int64_t *clear;
        int expected;
    } cases[] = {
        {"nonbinary", 0, &reference.mask[0][0][0], 2, NULL, NON_BINARY | RANK | ORDER},
        {"underfill", 0, &reference.mask[0][7][0], 0, NULL, CAPACITY | RANK},
        {"overfill", 0, &reference.mask[0][6][0], 1, NULL, CAPACITY | RANK},
        {"wrong winner", 0, &reference.mask[0][0][0], 1,
            &reference.mask[0][7][0], RANK | ORDER},
        {"tie", n, &reference.mask[0][1][n], 1,
            &reference.mask[0][0][n], RANK | ORDER},
        {"bypass", 0, &reference.out[0][0][0], 7, NULL, BYPASS},
        {"gate", 0, &reference.out[0][7][0], 0, NULL, GATE},
        {"threshold", 0, &reference.active[0][8][0], 1, NULL, THRESHOLD},
        {"early mask", 0, &reference.active[0][0][0], 0, NULL, THRESHOLD | PREFIX},
        {"early value", 0, &reference.causal[1][0][0], 0, NULL, CAUSAL_OUT | PREFIX},
        {"prefix input", 0, &batch.score[1][0][0], 11, NULL,
            FUTURE_ONLY | CAUSAL_OUT | PREFIX},
        {"unchanged", 8, &batch.score[1][8][8], -1, NULL,
            FUTURE_ONLY | GATE | THRESHOLD | CAUSAL_OUT},
        {"flips", 0, &reference.flips[0], 0, NULL, FLIPS},
        {"leakage", 0, &reference.leaks[0], 0, NULL, LEAKS},
        {"dense", 0, &reference.dense[0], 361, NULL, COST},
        {"lower", 0, &reference.routed[0], 1, NULL, COST | BOUNDS},
        {"lower equality", 2, &reference.routed[2], reference.dense[2] / 9, NULL,
            COST | BOUNDS},
        {"upper", 0, &reference.routed[0], 40, NULL, COST | BOUNDS},
        {"extreme", 0, &reference.routed[0], INT64_MAX, NULL, COST | BOUNDS},
        {"negative", 0, &reference.dense[0], INT64_MIN, NULL, COST | BOUNDS},
        {"full", 8, &reference.routed[8], 1, NULL, COST | BOUNDS},
        {"tail", WIDTH - 1, &reference.flips[WIDTH - 1], -1, NULL, FLIPS}
    };
    int count = (int)(sizeof cases / sizeof cases[0]);
    for (int i = 0; i < count; ++i) {
        const struct Mutation m = cases[i];
        int64_t saved = *m.field;
        *m.field = m.replacement;
        if (m.clear)
            *m.clear = 0;
        path.run(n, &batch, &reference, &actual, faults);
        for (int k = 0; k < WIDTH; ++k) {
            int expected = k == m.lane ? m.expected : 0;
            if (faults[k] != expected) {
                fprintf(stderr, "%s mutation %s lane=%d expected=%d got=%" PRId64 "\n",
                        path.name, m.name, k, expected, faults[k]);
                exit(EXIT_FAILURE);
            }
        }
        *m.field = saved;
        if (m.clear)
            *m.clear = 1;
    }
    return count;
}

static int64_t now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

static void bench(const Backend paths[3], int count)
{
    enum { SAMPLES = 9, RUNS = 3 };
    int64_t times[3][SAMPLES];
    generate(LIMIT);
    oracle(LIMIT);
    for (int p = 0; p < count; ++p)
        check(paths[p], LIMIT);
    for (int i = 0; i < SAMPLES; ++i) {
        for (int j = 0; j < count; ++j) {
            int p = (i + j) % count;
            int64_t elapsed = 0;
            for (int r = 0; r < RUNS; ++r) {
                int64_t start = now_ns();
                paths[p].run(LIMIT, &batch, &reference, &actual, faults);
                elapsed += now_ns() - start;
                if (memcmp(&actual, &reference, sizeof actual))
                    exit(EXIT_FAILURE);
                for (int k = 0; k < WIDTH; ++k)
                    if (faults[k])
                        exit(EXIT_FAILURE);
            }
            int pos = i;
            while (pos && times[p][pos - 1] > elapsed) {
                times[p][pos] = times[p][pos - 1];
                --pos;
            }
            times[p][pos] = elapsed;
        }
    }
    printf("benchmark T=%d batch=%d paired sequences samples=%d runs=%d\n",
           LIMIT, WIDTH, SAMPLES, RUNS);
    for (int p = 0; p < count; ++p) {
        double median = (double)times[p][SAMPLES / 2];
        printf("  %s median=%.1f ns/pair speedup=%.3fx\n", paths[p].name,
               median / (WIDTH * RUNS), times[0][SAMPLES / 2] / median);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench"))) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    Backend paths[3];
    int count = available(paths);
    int flips = 0, leaks = 0, causal_leaks = 0;
    for (int n = 1; n <= LIMIT; ++n) {
        generate(n);
        oracle(n);
        for (int k = 0; k < WIDTH; ++k) {
            int full = batch.capacity[k] == n;
            if ((full && (reference.flips[k] || reference.leaks[k])) ||
                (!full && k < n && (reference.flips[k] != 1 || reference.leaks[k] < 1))) {
                fputs("invalid constructive witness\n", stderr);
                return EXIT_FAILURE;
            }
            for (int i = 0; i + 1 < n; ++i) {
                if (reference.active[0][i][k] != reference.active[1][i][k] ||
                    reference.causal[0][i][k] != reference.causal[1][i][k]) {
                    ++causal_leaks;
                    break;
                }
            }
            flips += reference.flips[k] != 0;
            leaks += reference.leaks[k] != 0;
        }
        for (int p = 0; p < count; ++p)
            check(paths[p], n);
    }
    printf("native pairs=%d mask_flips=%d output_leaks=%d causal_leaks=%d dispatch=%s\n",
           LIMIT * WIDTH, flips, leaks, causal_leaks, paths[count - 1].name);
    if (causal_leaks)
        return EXIT_FAILURE;
    for (int p = 0; p < count; ++p) {
        int detected = mutate(paths[p]);
        printf("  %s differing_bits=0 mutations=%d/%d\n", paths[p].name, detected, detected);
    }
    if (argc == 2)
        bench(paths, count);
    return EXIT_SUCCESS;
}
