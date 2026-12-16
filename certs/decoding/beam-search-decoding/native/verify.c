/* Check the stored vectors, then differential-test independent generated inputs. */
#include "cases.h"
#include "engine.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TRIALS = 2048, LINE_CAP = 131072 };
static const struct engine *available[3];
static size_t engines, words, flips, stress_lanes, fixture_lanes;

static void fail(const char *what, size_t id)
{
    fprintf(stderr, "rejected case %zu (%s)\n", id, what);
    exit(EXIT_FAILURE);
}

static const char *difference(const struct output *a, const struct output *b)
{
#define CHECK_FIELD(f) if (memcmp(a->f, b->f, sizeof a->f)) return #f
    CHECK_FIELD(keep);
    CHECK_FIELD(masked);
    CHECK_FIELD(penalty);
    CHECK_FIELD(prefix);
    CHECK_FIELD(lengths);
    CHECK_FIELD(scores);
    CHECK_FIELD(indices);
#undef CHECK_FIELD
    return NULL;
}

/* Every active word must be written even if its expected value is zero.
   Bytes past each logical output must retain their original values. */
static void poison(struct output *out, const struct input *x)
{
    for (size_t i = 0; i < x->rows * x->cols; ++i) {
        out->keep[i] = ~out->keep[i];
        out->masked[i] = ~out->masked[i];
        out->penalty[i] = ~out->penalty[i];
        out->prefix[i] = ~out->prefix[i];
        out->scores[i] = ~out->scores[i];
    }
    for (size_t i = 0; i < x->rows; ++i)
        out->lengths[i] = ~out->lengths[i];
    for (size_t i = 0; i < x->k; ++i)
        out->indices[i] = ~out->indices[i];
}

static void inject(struct output *out, const struct output *oracle, size_t id,
                   void *field, size_t stride, size_t n)
{
    unsigned char *bytes = field;
    for (size_t pos = 0; pos < stride * n; ++pos) {
        for (int bit = 0; bit < CHAR_BIT; ++bit) {
            bytes[pos] ^= (unsigned char)(1u << bit);
            if (!difference(out, oracle))
                fail("undetected bit flip", id);
            bytes[pos] ^= (unsigned char)(1u << bit);
            ++flips;
        }
    }
}

static void exercise(const struct input *x, const struct output *fixture, size_t id)
{
    struct output want;
    memset(&want, 0xa5, sizeof want);
    if (!reference(x, &want))
        fail("domain or overflow", id);
    if (fixture && difference(fixture, &want))
        fail(difference(fixture, &want), id);
    size_t n = x->rows * x->cols;
    for (size_t i = 0; i < engines; ++i) {
        const struct engine *e = available[i];
        struct output got = want;
        poison(&got, x);
        e->penalty(x->logits, x->repeated, x->theta, got.penalty, n);
        for (size_t b = 0; b < x->rows; ++b) {
            size_t p = b * x->cols;
            e->min_p(x->mass + p, x->num, x->den, got.keep + p, x->cols);
            got.lengths[b] = e->scan(x->mass + p, x->target, got.prefix + p, x->cols);
        }
        e->mask(x->logits, got.keep, got.masked, n);
        e->expand(x->beam, x->token, got.scores, x->rows, x->cols);
        e->topk(got.scores, got.indices, n, x->k);
        const char *bad = difference(&got, &want);
        if (bad) {
            fprintf(stderr, "%s mismatch in %s\n", e->name, bad);
            fail("kernel", id);
        }
        words += 5 * n + x->rows + x->k;
        if (fixture) {
#define INJECT(f, len) inject(&got, &want, id, got.f, sizeof got.f[0], len)
            INJECT(keep, n);
            INJECT(masked, n);
            INJECT(penalty, n);
            INJECT(prefix, n);
            INJECT(lengths, x->rows);
            INJECT(scores, n);
            INJECT(indices, x->k);
#undef INJECT
        }
    }
}

/* The two log-probability fixtures have exact integer log2 entries.
   Scale by 2^16 to check the conditional distributions and the joint law. */
static bool unit_mass(const int64_t *logs, size_t n)
{
    int64_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        if (logs[i] < -16 || logs[i] > 0)
            return false;
        total += INT64_C(1) << (16 + logs[i]);
    }
    return total == 65536;
}

static void witnesses(const struct input *x, const struct output *y, size_t id)
{
    for (size_t j = 1; j < x->rows * x->cols; ++j)
        if (j % x->cols && x->mass[j] > x->mass[j - 1])
            fail("nucleus ordering", id);
    if (id == 6 || id == 12) {
        if (!unit_mass(x->beam, x->rows) || !unit_mass(y->scores, x->rows * x->cols))
            fail("beam or joint probability", id);
        for (size_t b = 0; b < x->rows; ++b)
            if (!unit_mass(x->token + b * x->cols, x->cols))
                fail("conditional probability", id);
    }
    if (id >= 28) {
        int64_t unit = id < 30 ? INT64_C(67108864) : INT64_C(1024);
        int64_t delta = id % 2 ? -1 : 1;
        int64_t rounded = unit * 7 / 8;
        if (x->cols < 6 || y->prefix[x->cols - 1] != unit ||
            x->target != rounded + 4 * delta || y->prefix[3] != rounded + 6 * delta ||
            y->lengths[0] != (id % 2 ? 5u : 4u))
            fail("nucleus boundary", id);
    }
}

static void vectors(const char *path)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    char line[LINE_CAP];
    size_t len = 0, id = 0;
    int c;
    while ((c = fgetc(file)) != EOF) {
        if (c != '\n') {
            if (c == 0 || len + 1 >= sizeof line)
                fail("invalid or oversized record", id);
            line[len++] = (char)c;
            continue;
        }
        line[len] = '\0';
        struct input x;
        struct output y;
        memset(&y, 0xa5, sizeof y);
        if (id >= RECORDS || !decode(line, id, &x, &y))
            fail("vector syntax or order", id);
        exercise(&x, &y, id);
        witnesses(&x, &y, id);
        fixture_lanes += x.rows * x.cols;
        ++id;
        len = 0;
    }
    if (ferror(file) || fclose(file) || len || id != RECORDS)
        fail("truncated or missing records", id);
}

/* Fixed seed, unsigned arithmetic modulo 2^64. */
static uint64_t next_value(void)
{
    static uint64_t state = UINT64_C(0x48c72b28a13de92b);
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static void stress(void)
{
    const int64_t penalties[] = {2, 2, 3, 5, 127, 65537, 1000000007, 3037000499};
    for (size_t t = 0; t < TRIALS; ++t) {
        struct input x;
        x.rows = 1 + (t / MAX_COLS) % MAX_ROWS;
        x.cols = 1 + t % MAX_COLS;
        size_t n = x.rows * x.cols;
        x.k = (t % 5 == 0) ? n : next_value() % (n + 1);
        x.theta = penalties[next_value() % 8];
        x.den = 1 + (int64_t)(next_value() % 100000);
        x.num = (int64_t)(next_value() % (uint64_t)(x.den + 1));
        x.target = 1 + (int64_t)(next_value() % (x.cols * UINT64_C(1000000000000)));
        for (size_t b = 0; b < x.rows; ++b)
            x.beam[b] = t % 3 == 0 ? 0 : -(int64_t)(next_value() >> 2);
        for (size_t j = 0; j < n; ++j) {
            x.repeated[j] = (int64_t)(next_value() % 2);
            int64_t scale = x.repeated[j] ? x.theta * x.theta : x.theta;
            int64_t value = (int64_t)(next_value() >> 1);
            x.logits[j] = (j + t) % 2 ? -value / scale : value / (x.repeated[j] ? 1 : x.theta);
            x.mass[j] = 1 + (int64_t)(next_value() % UINT64_C(1000000000000));
            x.token[j] = t % 3 == 0 ? -(int64_t)(next_value() % 5) : -(int64_t)(next_value() >> 2);
        }
        exercise(&x, NULL, RECORDS + t);
        stress_lanes += n;
    }
}

int main(int argc, char **argv)
{
    if (argc > 2)
        return EXIT_FAILURE;
    const enum backend choices[] = {SCALAR, AVX2, AVX512F};
    for (size_t i = 0; i < 3; ++i) {
        const struct engine *e = get_engine(choices[i]);
        if (e)
            available[engines++] = e;
        else
            printf("SKIP backend=%s (unsupported)\n", i == 2 ? "avx512f" : "avx2");
    }
    if (!engines || !get_engine(SCALAR) || get_engine(AUTO) != available[engines - 1])
        fail("dispatch", 0);
    vectors(argc == 2 ? argv[1] : "data/native.jsonl");
    stress();
    printf("native PASS records=%d lanes=%zu stress=%d stress_lanes=%zu backends=",
           RECORDS, fixture_lanes, TRIALS, stress_lanes);
    for (size_t i = 0; i < engines; ++i)
        printf("%s%s", i ? "," : "", available[i]->name);
    printf(" auto=%s output_words=%zu differing_bits=0 rejected_flips=%zu\n",
           get_engine(AUTO)->name, words, flips);
    return EXIT_SUCCESS;
}
