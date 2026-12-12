#include "batch.h"
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static Inputs input;
static Results expected, result;

enum { FIELDS = INPUTS + GIBBS, LINE_SIZE = 2048 };

static bool parse(const char *line, int64_t values[FIELDS])
{
    /* The fixture uses compact decimal arrays, terminated by LF. */
    if (*line++ != '[')
        return false;
    for (int j = 0; j < FIELDS; ++j) {
        const char *first = line + (*line == '-');
        if (*first < '0' || *first > '9' ||
            (*first == '0' && (first != line || (first[1] >= '0' && first[1] <= '9'))))
            return false;
        char *end;
        errno = 0;
        intmax_t n = strtoimax(line, &end, 10);
        if (errno || n < INT64_MIN || n > INT64_MAX ||
            *end != (j == FIELDS - 1 ? ']' : ','))
            return false;
        values[j] = (int64_t)n;
        line = end + 1;
    }
    return strcmp(line, "\n") == 0;
}

static bool admissible(const Inputs *in, int i)
{
    int p = 0, q = 0;
    for (int j = 0; j < K; ++j) {
        int64_t a = in->v[A + j][i], b = in->v[B + j][i];
        int64_t t = in->v[T + j][i], s = in->v[S + j][i];
        if (a < 1 || a > 7 || b < 1 || b > 7 ||
            t < -1024 || t > 1024 || s < -1024 || s > 1024)
            return false;
        p += DEN >> a;
        q += DEN >> b;
    }
    return p == DEN && q == DEN;
}

static bool read_fixture(FILE *file)
{
    for (int i = 0; i < ROWS; ++i) {
        char line[LINE_SIZE];
        int64_t fields[FIELDS];
        if (!fgets(line, sizeof line, file) || !parse(line, fields)) {
            fprintf(stderr, "invalid record %d\n", i + 1);
            return false;
        }
        for (int j = 0; j < INPUTS; ++j)
            input.v[j][i] = fields[j];
        if (!admissible(&input, i)) {
            fprintf(stderr, "input outside domain at record %d\n", i + 1);
            return false;
        }
        for (int j = 0; j < GIBBS; ++j)
            expected.v[j][i] = fields[INPUTS + j];
        expected.v[GIBBS][i] = 1;
    }
    return fgetc(file) == EOF && !ferror(file);
}

static bool matches(const Results *computed, const Results *fixture, int i)
{
    for (int j = 0; j < OUTPUTS; ++j)
        if (computed->v[j][i] != fixture->v[j][i])
            return false;
    return true;
}

static int64_t square(int64_t x)
{
    return x * x;
}

/* Never do arithmetic on untrusted result fields. */
static bool audit(const Inputs *in, const Results *out, int i)
{
    int64_t hp = 0, hq = 0, hpq = 0, hqp = 0;
    bool same = true;
    for (int j = 0; j < K; ++j) {
        int64_t a = in->v[A + j][i], b = in->v[B + j][i];
        int64_t p = DEN / (1 << a), q = DEN / (1 << b);
        hp += p * a;
        hpq += p * b;
        hq += q * b;
        hqp += q * a;
        same &= p == q;
    }
    int64_t f = hpq - hp, r = hqp - hq;
    if (f < 0 || r < 0 || (f == 0) != same || (r == 0) != same ||
        out->v[GIBBS][i] != 1 || out->v[FORWARD][i] != f ||
        out->v[REVERSE][i] != r || out->v[DEFECT][i] != llabs(f - r))
        return false;

    /* Pairwise differences remove both additive shifts exactly. */
    int64_t raw = 0, center = 0, sum = 0, v[K] = {0}, total = 0;
    for (int j = 0; j < K; ++j) {
        int64_t s = in->v[S + j][i], t = in->v[T + j][i], g = 0;
        sum += s - t;
        raw += K * square(s - t);
        for (int k = 0; k < K; ++k) {
            int64_t ds = s - in->v[S + k][i], dt = t - in->v[T + k][i];
            g += ds - dt;
            v[j] += square(ds) - square(dt);
            if (k < j)
                center += square(ds - dt);
        }
        if (out->v[GRAD + j][i] != g)
            return false;
        total += v[j];
    }
    for (int j = 0; j < K; ++j)
        if (out->v[SECOND + j][i] != K * (K * v[j] - total))
            return false;
    return raw == center + square(sum) && out->v[RAW][i] == raw &&
           out->v[CENTER][i] == center && out->v[GAUGE][i] == square(sum);
}

static int input_mutations(void)
{
    int rejected = 0;
    for (int j = 0; j < INPUTS; ++j) {
        int64_t prior = input.v[j][0];
        input.v[j][0] = j < T ? 0 : -1025;
        if (!admissible(&input, 0))
            ++rejected;
        input.v[j][0] = j < T ? 8 : 1025;
        if (!admissible(&input, 0))
            ++rejected;
        if (j < T) {
            /* Legal depth, wrong normalizer. */
            input.v[j][0] = prior == 1 ? 2 : 1;
            if (!admissible(&input, 0))
                ++rejected;
        } else {
            /* Legal logit, stale certificate. */
            input.v[j][0] = prior == 1024 ? prior - 1 : prior + 1;
            if (admissible(&input, 0) && !audit(&input, &expected, 0))
                ++rejected;
        }
        input.v[j][0] = prior;
    }
    /* Replace one uniform distribution at a time, conserving total mass. */
    for (int start = A; start <= B; start += K) {
        int64_t old[K];
        for (int j = 0; j < K; ++j) {
            old[j] = input.v[start + j][0];
            input.v[start + j][0] = j < 7 ? j + 1 : 7;
        }
        if (admissible(&input, 0) && !audit(&input, &expected, 0))
            ++rejected;
        for (int j = 0; j < K; ++j)
            input.v[start + j][0] = old[j];
    }
    return rejected;
}

static bool verify(Backend backend)
{
    /* A skipped write cannot inherit the preceding backend's answer. */
    memset(&result, 0xa5, sizeof result);
    backend.kl(&input, &result);
    backend.logits(&input, &result);
    int rejected = 0;
    for (int i = 0; i < ROWS; ++i) {
        if (!matches(&result, &expected, i) || !audit(&input, &result, i)) {
            fprintf(stderr, "%s mismatch at record %d\n", backend.name, i + 1);
            return false;
        }
        /* Rotate through all 64 bits, including the sign bit. Require both
           comparison and independent algebra to catch each single fault. */
        for (int j = 0; j < OUTPUTS; ++j) {
            int bit = (i * OUTPUTS + j) % 64;
            int64_t mask = bit == 63 ? INT64_MIN : INT64_C(1) << bit;
            result.v[j][i] ^= mask;
            if (!matches(&result, &expected, i) && !audit(&input, &result, i))
                ++rejected;
            result.v[j][i] ^= mask;
        }
    }
    if (rejected != ROWS * OUTPUTS) {
        fprintf(stderr, "%s missed result corruption\n", backend.name);
        return false;
    }
    printf("native %s words=%d differing_bits=0 result_mutations_rejected=%d\n",
           backend.name, ROWS * OUTPUTS, rejected);
    return true;
}

enum { ROUNDS = 9, BATCHES = 1024 };

static int compare_double(const void *left, const void *right)
{
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static bool benchmark(const Backend *list, int n, bool logits)
{
    double samples[MAX_BACKENDS][ROUNDS];
    for (int r = 0; r < ROUNDS; ++r) {
        for (int k = 0; k < n; ++k) {
            int id = (k + r) % n;
            /* A volatile function pointer forces all repeated calls. */
            volatile Kernel run = logits ? list[id].logits : list[id].kl;
            run(&input, &result);
            clock_t begin = clock();
            for (int b = 0; b < BATCHES; ++b)
                run(&input, &result);
            clock_t end = clock();
            if (begin == (clock_t)-1 || end == (clock_t)-1 || end <= begin)
                return false;
            samples[id][r] = (double)(end - begin) * 1e9 /
                             ((double)CLOCKS_PER_SEC * BATCHES * ROWS);
            for (int i = 0; i < ROWS; ++i)
                if (!matches(&result, &expected, i))
                    return false;
        }
    }
    printf("bench %s median_ns/row (%d rounds x %d batches)", logits ? "logits" : "kl",
           ROUNDS, BATCHES);
    for (int id = 0; id < n; ++id) {
        qsort(samples[id], ROUNDS, sizeof(double), compare_double);
        double median = samples[id][ROUNDS / 2];
        printf(" %s=%.3f (%.2fx)", list[id].name, median, samples[0][ROUNDS / 2] / median);
    }
    putchar('\n');
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "--bench"))) {
        fprintf(stderr, "usage: engine data/native.jsonl [--bench]\n");
        return EXIT_FAILURE;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file) {
        perror("open fixture");
        return EXIT_FAILURE;
    }
    bool loaded = read_fixture(file);
    if (fclose(file) || !loaded) {
        fprintf(stderr, "failed to read exact fixture\n");
        return EXIT_FAILURE;
    }
    int rejected = input_mutations();
    if (rejected != 3 * INPUTS + 2) {
        fprintf(stderr, "missed input corruption\n");
        return EXIT_FAILURE;
    }
    Backend list[MAX_BACKENDS];
    int n = dispatch(list);
    printf("native rows=%d classes=%d selected=%s input_mutations_rejected=%d\n",
           ROWS, K, list[n - 1].name, rejected);
    for (int id = 0; id < n; ++id)
        if (!verify(list[id]))
            return EXIT_FAILURE;
    if (argc == 3 && (!benchmark(list, n, false) || !benchmark(list, n, true))) {
        fprintf(stderr, "timing or post-timing validation failed\n");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
