#include "engine.h"

#include <stdio.h>
#include <string.h>

static int identical(const Report *a, const Report *b, size_t lanes)
{
    size_t bytes = lanes * sizeof(int64_t);
    return memcmp(a->peak, b->peak, bytes) == 0
        && memcmp(a->finish, b->finish, bytes) == 0
        && memcmp(a->idle, b->idle, bytes) == 0
        && memcmp(a->left, b->left, bytes) == 0
        && memcmp(a->right, b->right, bytes) == 0
        && memcmp(a->invalid, b->invalid, bytes) == 0;
}

enum Verdict verify(const Job *job, const Kernel kernels[], size_t n)
{
    int bad = 0;
    int64_t span = 0;
    for (size_t t = 0; t < job->tiles; ++t) {
        const Tile *tile = job->tile + t;
        Report ref;
        kernels[0].schedule(job, tile, &ref);
        for (size_t k = 1; k < n; ++k) {
            Report got;
            kernels[k].schedule(job, tile, &got);
            if (!identical(&ref, &got, tile->lanes))
                return MISMATCH;
        }
        for (size_t r = 0; r < tile->lanes; ++r) {
            bad |= ref.invalid[r] != 0;
            if (ref.finish[r] > span)
                span = ref.finish[r];
        }
    }
    Sums ref = kernels[0].gradient(job);
    for (size_t k = 1; k < n; ++k) {
        Sums got = kernels[k].gradient(job);
        if (ref.natural != got.natural || ref.ordered != got.ordered)
            return MISMATCH;
    }
    bad |= span != job->span || ref.natural != job->total || ref.ordered != job->total;
    return bad ? INVALID : VALID;
}

/* Two ranks, two inputs, serial issue. Each fault targets one constraint.
   Semantic mutants must reach the kernels and agree on the rejection. */
static const char fixture[] =
    "1\n2 2 1 2 2 2 26 7 13 0\n1 1\n"
    "0 0 0 0 2\n1 0 0 2 4\n1 0 1 4 6\n1 0 2 6 8\n0 0 1 8 10\n0 0 2 10 12\n"
    "0 1 0 12 14\n1 1 0 14 16\n1 1 1 16 18\n1 1 2 18 20\n0 1 1 22 24\n0 1 2 24 26\n"
    "7 1\n-9 0\n-2\n";

static const struct {
    const char *from, *to;
    enum Verdict want;
} faults[] = {
    /* Each of these is legal with split work and invalid when attached. */
    {"1 0 2 6 8\n0 0 1 8 10\n0 0 2 10 12", "0 0 1 6 8\n1 0 2 6 8\n0 0 2 8 10", VALID},
    {"1 1 2 18 20", "1 1 2 19 21", VALID},
    {"1 0 0 2 4", "1 0 0 1 3", INVALID},                    /* F <- F */
    {"1 0 2 6 8\n0 0 1 8 10", "0 0 1 5 7\n1 0 2 6 8", INVALID}, /* B <- B */
    {"1 0 0 2 4\n1 0 1 4 6", "1 0 1 2 4\n1 0 0 4 6", INVALID},  /* B <- F */
    {"1 0 1 4 6\n1 0 2 6 8", "1 0 2 4 6\n1 0 1 6 8", INVALID},  /* W <- B */
    {"0 1 0 12 14", "0 1 0 11 13", INVALID},                /* overlap */
    {"0 0 0 0 2", "0 0 0 0 1", INVALID},                    /* duration */
    {"\n1 1\n", "\n1 2\n", INVALID},                        /* peak */
    {"26 7 13", "30 3 5", INVALID},                          /* makespan */
    {"26 7 13", "26 1 3", INVALID},                          /* ratio */
    {"7 1\n", "8 1\n", INVALID},                            /* gradient */
    {"-2\n", "-3\n", INVALID},                              /* sum */
    {"26 7 13 0", "26 7 13 2", MALFORMED},
    {"26 7 13", "26 14 26", MALFORMED},
    {"26 7 13", "26 1 0", MALFORMED},
    {"2 2 1 2", "2 2 1000000 2", MALFORMED},
    {"0 1 0 12 14", "0 0 0 12 14", MALFORMED},
    {"0 1 0 12 14", "2 1 0 12 14", MALFORMED},
    {"0 1 0 12 14", "0 2 0 12 14", MALFORMED},
    {"0 1 0 12 14", "0 1 3 12 14", MALFORMED},
    {"0 1 0 12 14", "0 1 0 9 11", MALFORMED},
    {"0 1 0 12 14", "0 1 0 12 12", MALFORMED},
    {"-9 0", "-9 1", MALFORMED},
    {"-9 0", "-9 -1", MALFORMED},
    {"-9 0", "-9 2", MALFORMED},
    {"7 1\n", "9223372036854775807 1\n", MALFORMED},
    {"7 1\n", "-9223372036854775808 1\n", MALFORMED},
    {"-2\n", "9223372036854775808\n", MALFORMED},
    {"-2\n", "", MALFORMED},
    {"-2\n", "-2 0\n", MALFORMED},
    {"-2\n", "-2x\n", MALFORMED}
};

size_t mutations(const Kernel kernels[], size_t n)
{
    Suite suite = {0};
    if (!decode(fixture, &suite))
        return 0;
    int ok = verify(suite.jobs, kernels, n) == VALID;
    ++suite.jobs[0].ordered[0];
    ok &= verify(suite.jobs, kernels, n) == INVALID;
    --suite.jobs[0].ordered[0];
    suite.jobs[0].tile[0].steps[0].delta[1] = -1;
    ok &= verify(suite.jobs, kernels, n) == INVALID;
    release(&suite);
    if (!ok)
        return 0;

    size_t count = sizeof(faults) / sizeof(faults[0]);
    for (size_t i = 0; i < count; ++i) {
        const char *src = strstr(fixture, faults[i].from);
        if (!src)
            return 0;
        char text[sizeof(fixture) + 64];
        int len = snprintf(text, sizeof(text), "%.*s%s%s", (int)(src - fixture), fixture,
                           faults[i].to, src + strlen(faults[i].from));
        if (len < 0 || (size_t)len >= sizeof(text))
            return 0;
        enum Verdict got = MALFORMED;
        if (decode(text, &suite)) {
            got = verify(suite.jobs, kernels, n);
            release(&suite);
        }
        if (faults[i].want == VALID) {
            char *header = strstr(text, "26 7 13 0");
            if (got != VALID || !header)
                return 0;
            header[strlen("26 7 13 ")] = '1';
            if (!decode(text, &suite))
                return 0;
            got = verify(suite.jobs, kernels, n);
            release(&suite);
        }
        if (got != (faults[i].want == VALID ? INVALID : faults[i].want)) {
            fprintf(stderr, "fault %zu produced verdict %d\n", i + 1, (int)got);
            return 0;
        }
    }
    return count + 2;
}
