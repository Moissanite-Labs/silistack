#include "engine.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>

enum { MAX_EVENTS = 1000000, MAX_CASES = 4096 };

static int read_fields(const char **input, int64_t *out, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        char *end;
        errno = 0;
        intmax_t x = strtoimax(*input, &end, 10);
        if (errno || end == *input || (*end && !isspace((unsigned char)*end))
            || x < INT64_MIN || x > INT64_MAX)
            return 0;
        out[i] = x;
        *input = end;
    }
    return 1;
}

static int64_t gcd(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t rem = a % b;
        a = b;
        b = rem;
    }
    return a;
}

static int schedule(const char **input, Job *job, const int64_t duration[3])
{
    size_t count = job->length * job->p;
    int64_t *finish = malloc(count * sizeof(*finish));
    size_t *next = calloc(job->p, sizeof(*next));
    int ok = 0;
    if (!finish || !next)
        goto cleanup;
    /* A predecessor absent at issue time cannot have finished already.
       Positive durations make this sentinel larger than all legal starts. */
    for (size_t i = 0; i < count; ++i)
        finish[i] = INT64_MAX;
    int64_t previous = 0;
    for (size_t i = 0; i < count; ++i) {
        int64_t x[5];
        if (!read_fields(input, x, 5)
            || x[0] < 0 || x[0] >= (int64_t)(job->p * job->v)
            || x[1] < 0 || x[1] >= (int64_t)job->m
            || x[2] < F || x[2] > W || x[3] < previous || (i == 0 && x[3] != 0)
            || x[4] > INT32_MAX || x[4] <= x[3])
            goto cleanup;
        previous = x[3];
        size_t stage = (size_t)x[0], mb = (size_t)x[1], op = (size_t)x[2];
        size_t rank = stage % job->p, r = rank % LANES;
        size_t id = 3 * (stage * job->m + mb) + op;
        if (finish[id] != INT64_MAX || next[rank] >= job->length)
            goto cleanup;
        Step *s = job->tile[rank / LANES].steps + next[rank]++;
        s->start[r] = x[3];
        s->end[r] = x[4];
        s->duration[r] = duration[op];
        /* With rank exclusivity, no local event lies strictly inside F or W.
           The live-count maxima therefore need just one step per operation. */
        s->delta[r] = (op == F) - (op == W);
        if (op != F)
            s->local[r] = finish[id - 1];
        if (op == F && stage > 0)
            s->remote[r] = finish[id - 3 * job->m];
        if (op == B && stage + 1 < job->p * job->v)
            s->remote[r] = finish[id + 3 * job->m + (size_t)job->attached];
        finish[id] = x[4];
    }
    /* Exactly count distinct in-range IDs exhaust the Cartesian product. */
    ok = 1;
cleanup:
    free(next);
    free(finish);
    return ok;
}

static int gradients(const char **input, Job *job)
{
    size_t *order = malloc(job->m * sizeof(*order));
    unsigned char *seen = calloc(job->m, 1);
    int ok = 0;
    /* Zero padding supports complete loads at the final partial vector. */
    job->natural = calloc(job->m + LANES - 1, sizeof(int64_t));
    job->ordered = calloc(job->m + LANES - 1, sizeof(int64_t));
    if (!job->natural || !job->ordered || !order || !seen)
        goto cleanup;
    int64_t room = INT64_MAX;
    for (size_t i = 0; i < job->m; ++i) {
        int64_t x[2];
        if (!read_fields(input, x, 2) || x[1] < 0 || x[1] >= (int64_t)job->m
            || seen[x[1]] || x[0] < -room || x[0] > room)
            goto cleanup;
        /* Every parenthesization and every lane sum now fit signed int64. */
        room -= x[0] < 0 ? -x[0] : x[0];
        seen[x[1]] = 1;
        order[i] = (size_t)x[1];
        job->natural[i] = x[0];
    }
    for (size_t i = 0; i < job->m; ++i)
        job->ordered[i] = job->natural[order[i]];
    ok = read_fields(input, &job->total, 1);
cleanup:
    free(order);
    free(seen);
    return ok;
}

static int parse_job(const char **input, Suite *suite, Job *job)
{
    int64_t x[10];
    if (!read_fields(input, x, 10) || (x[9] != 0 && x[9] != 1))
        return 0;
    for (size_t i = 0; i < 3; ++i)
        if (x[i] < 1 || x[i] > MAX_EVENTS)
            return 0;
    for (size_t i = 3; i < 9; ++i)
        if (x[i] < (i == 7 ? 0 : 1) || x[i] > INT32_MAX)
            return 0;
    int64_t count = 3 * x[0] * x[1] * x[2];
    if (x[0] < 2 || x[1] < x[0] || count > MAX_EVENTS - (int64_t)suite->events
        || x[7] >= x[8] || gcd(x[7], x[8]) != 1)
        return 0;
    /* Busy <= span. Both cross-products in the kernels are at most
       INT32_MAX squared. Durations repeat exactly m*v times per rank. */
    if (x[1] * x[2] * (x[3] + x[4] + x[5]) > x[6])
        return 0;
    job->p = (size_t)x[0];
    job->m = (size_t)x[1];
    job->v = (size_t)x[2];
    job->span = x[6];
    job->numerator = x[7];
    job->denominator = x[8];
    job->attached = x[9];
    job->length = 3 * job->m * job->v;
    suite->events += (size_t)count;
    suite->gradients += job->m;
    job->tiles = (job->p + LANES - 1) / LANES;
    job->tile = calloc(job->tiles, sizeof(Tile));
    if (!job->tile)
        return 0;
    for (size_t i = 0; i < job->tiles; ++i) {
        Tile *tile = job->tile + i;
        size_t remaining = job->p - LANES * i;
        tile->lanes = remaining < LANES ? remaining : LANES;
        tile->steps = calloc(job->length, sizeof(Step));
        if (!tile->steps || !read_fields(input, tile->expected, tile->lanes))
            return 0;
    }
    return schedule(input, job, x + 3) && gradients(input, job);
}

void release(Suite *suite)
{
    for (size_t i = 0; i < suite->count; ++i) {
        Job *job = suite->jobs + i;
        if (job->tile)
            for (size_t j = 0; j < job->tiles; ++j)
                free(job->tile[j].steps);
        free(job->tile);
        free(job->ordered);
        free(job->natural);
    }
    free(suite->jobs);
    *suite = (Suite){0};
}

int decode(const char *input, Suite *suite)
{
    int64_t n;
    if (!read_fields(&input, &n, 1) || n < 1 || n > MAX_CASES)
        return 0;
    suite->jobs = calloc((size_t)n, sizeof(Job));
    if (!suite->jobs)
        return 0;
    suite->count = (size_t)n;
    for (size_t i = 0; i < suite->count; ++i)
        if (!parse_job(&input, suite, suite->jobs + i)) {
            release(suite);
            return 0;
        }
    while (isspace((unsigned char)*input))
        ++input;
    if (*input) {
        release(suite);
        return 0;
    }
    return 1;
}
