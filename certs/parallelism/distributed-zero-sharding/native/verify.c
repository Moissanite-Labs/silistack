#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum task { RING, BUCKETS };
enum fault {
    NONE, DROP_REDUCE, SHIFT_OWNER, SKIP_BATCH, OVERWRITE, OMIT_TAIL,
    DROP_GATHER, FLIP_DATA, FLIP_PADDING, FLIP_CHECKSUM
};
enum verdict { OK, BAD_OWNER, BAD_DATA, BAD_PADDING, BAD_CHECKSUM };

struct sample {
    size_t n, length, batches, width, stride;
    int64_t *input;   /* [batch][source][padded coordinate] */
    int64_t *row;     /* [rank][padded coordinate] */
    int64_t *dense;
    uint64_t digest;
};

static void require(int truth, const char *why)
{
    if (!truth) {
        fprintf(stderr, "FAIL %s\n", why);
        exit(EXIT_FAILURE);
    }
}

static uint64_t checksum(const int64_t *row, size_t count)
{
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < count; ++i)
        h = (h ^ (uint64_t)row[i]) * UINT64_C(1099511628211);
    return h;
}

/* This sufficient bound covers every subset, including all partial sums. */
static int bounded(const struct sample *s)
{
    size_t terms = s->n * s->batches;
    int64_t limit = INT64_MAX / (int64_t)terms;
    for (size_t i = 0; i < terms * s->stride; ++i) {
        int64_t v = s->input[i];
        if (v < -limit || v > limit || (i % s->stride >= s->length && v != 0))
            return 0;
    }
    return 1;
}

static struct sample prepare(size_t n, size_t length, size_t batches)
{
    /* Bound all dimension products before allocation, including on 32-bit. */
    require(n && n <= 32 && length && length <= 65536 && batches && batches <= 8,
            "invalid dimensions");
    size_t width = (length + n - 1) / n, stride = width * n, terms = batches * n;
    struct sample s = {n, length, batches, width, stride,
                       calloc(terms * stride, sizeof(int64_t)),
                       calloc(n * stride, sizeof(int64_t)),
                       calloc(stride, sizeof(int64_t)), 0};
    require(s.input && s.row && s.dense, "allocation");

    uint64_t state = 1;
    int64_t limit = INT64_MAX / (int64_t)terms;
    for (size_t j = 0; j < terms; ++j) {
        for (size_t i = 0; i < length; ++i) {
            state = state * UINT64_C(6364136223846793005) + 1;
            int64_t v = (int64_t)(state >> 16) - (INT64_C(1) << 47);
            /* Exercise both ends of the certified interval. */
            s.input[j * stride + i] = i == 0 ? limit : i == 1 ? -limit : v;
        }
    }
    require(bounded(&s), "unsafe sum or nonzero input padding");

    /* Element-major oracle, independent of routing and the vector kernels. */
    for (size_t i = 0; i < length; ++i)
        for (size_t j = terms; j > 0; --j)
            s.dense[i] += s.input[(j - 1) * stride + i];
    s.digest = checksum(s.dense, length);
    return s;
}

static void release(struct sample *s)
{
    free(s->input);
    free(s->row);
    free(s->dense);
}

/* The incoming and outgoing chunks on a rank differ within each round.
   Thus in-place sends implement the same transition as simultaneous sends. */
static void reduce_scatter(const struct sample *s, const struct engine *e, enum fault f)
{
    const size_t n = s->n;
    memcpy(s->row, s->input, n * s->stride * sizeof(int64_t));
    for (size_t round = 0; round + 1 < n; ++round) {
        for (size_t r = 0; r < n; ++r) {
            if (f == DROP_REDUCE && r == 0 && round == n - 2)
                continue;
            size_t chunk = (r + n - 1 - round + (f == SHIFT_OWNER)) % n;
            int64_t *base = s->row + chunk * s->width;
            e->add(base + ((r + 1) % n) * s->stride, base + r * s->stride, s->width);
        }
    }
}

static void buckets(const struct sample *s, const struct engine *e, enum fault f)
{
    for (size_t owner = 0; owner < s->n; ++owner) {
        size_t start = owner * s->width;
        int64_t *dst = s->row + owner * s->stride + start;
        memset(dst, 0, s->width * sizeof(*dst));
        for (size_t b = 0; b < s->batches; ++b) {
            if (f == SKIP_BATCH && b == 1)
                continue;
            if (f == OVERWRITE && b == 1)
                memset(dst, 0, s->width * sizeof(*dst));
            for (size_t r = 0; r < s->n; ++r) {
                const int64_t *src = s->input + (b * s->n + r) * s->stride + start;
                e->add(dst, src, s->width - (f == OMIT_TAIL));
            }
        }
    }
}

static void allgather(const struct sample *s, const struct engine *e, enum fault f)
{
    const size_t n = s->n;
    for (size_t round = 0; round + 1 < n; ++round) {
        for (size_t r = 0; r < n; ++r) {
            if (f == DROP_GATHER && r == n - 1 && round == n - 2)
                continue;
            int64_t *base = s->row + (r + n - round) % n * s->width;
            e->copy(base + ((r + 1) % n) * s->stride, base + r * s->stride, s->width);
        }
    }
}

static enum verdict replicas(const struct sample *s, enum fault f)
{
    if (f == FLIP_DATA)
        s->row[s->stride] ^= INT64_C(1) << 42;
    if (f == FLIP_PADDING)
        s->row[s->length] ^= 1;
    for (size_t r = 0; r < s->n; ++r) {
        const int64_t *row = s->row + r * s->stride;
        if (memcmp(row, s->dense, s->length * sizeof(*row)))
            return BAD_DATA;
        for (size_t i = s->length; i < s->stride; ++i)
            if (row[i] != 0)
                return BAD_PADDING;
        uint64_t h = checksum(row, s->length);
        if (f == FLIP_CHECKSUM && r == 1)
            h ^= 1;
        if (h != s->digest)
            return BAD_CHECKSUM;
    }
    return OK;
}

typedef void reduction(const struct sample *, const struct engine *, enum fault);
static reduction *const reduce[] = {reduce_scatter, buckets};
static const char *const labels[] = {"ring", "buckets"};

static enum verdict verify(const struct sample *s, const struct engine *e,
                           enum task task, enum fault f)
{
    /* Poison non-owner slots so a missing copy cannot reuse a previous run. */
    memset(s->row, 0x55, s->n * s->stride * sizeof(int64_t));
    reduce[task](s, e, f);
    for (size_t r = 0; r < s->n; ++r) {
        size_t start = r * s->width;
        if (memcmp(s->row + r * s->stride + start, s->dense + start,
                   s->width * sizeof(int64_t)))
            return BAD_OWNER;
    }
    allgather(s, e, f);
    return replicas(s, f);
}

static size_t mutations(const struct engine *e, enum task task)
{
    struct sample s = prepare(5, 53, task == RING ? 1 : 4);
    require(verify(&s, e, task, NONE) == OK, "mutation control");

    size_t killed = 0;
    for (enum fault f = DROP_REDUCE; f <= FLIP_CHECKSUM; ++f) {
        if ((task == BUCKETS && f <= SHIFT_OWNER) ||
            (task == RING && f >= SKIP_BATCH && f <= OMIT_TAIL))
            continue;
        enum verdict wanted = f < DROP_GATHER ? BAD_OWNER :
                             f == FLIP_PADDING ? BAD_PADDING :
                             f == FLIP_CHECKSUM ? BAD_CHECKSUM : BAD_DATA;
        enum verdict seen = verify(&s, e, task, f);
        if (seen != wanted) {
            fprintf(stderr, "FAIL %s %s fault=%d got=%d expected=%d\n",
                    e->name, labels[task], f, seen, wanted);
            exit(EXIT_FAILURE);
        }
        ++killed;
    }
    s.input[s.length] = 1;
    require(!bounded(&s), "accepted nonzero padding");
    s.input[s.length] = 0;
    s.input[0] = INT64_MIN;
    require(!bounded(&s), "accepted unsafe negative input");
    s.input[0] = INT64_MAX;
    require(!bounded(&s), "accepted unsafe positive input");
    release(&s);
    return killed + 3;
}

static void check(const struct engine **paths, size_t count)
{
    const size_t ranks[] = {1, 2, 3, 4, 5, 7, 8, 16, 17};
    size_t cases = 0, replicas_checked = 0, killed = 0;
    uint64_t digest = 0;
    for (enum task t = RING; t <= BUCKETS; ++t) {
        for (size_t j = 0; j < sizeof ranks / sizeof ranks[0]; ++j) {
            size_t n = ranks[j];
            /* Exercise every SIMD tail, exact tiles and empty owners. */
            const size_t lengths[] = {1, n, 2*n, 3*n, 4*n, 5*n, 6*n, 7*n, 8*n,
                                      8*n+1, 11*n-1, 16*n, 17*n-1, 4099};
            for (size_t k = 0; k < sizeof lengths / sizeof lengths[0]; ++k) {
                struct sample s = prepare(n, lengths[k], t == RING ? 1 : 2 + k % 7);
                for (size_t p = 0; p < count; ++p) {
                    if (verify(&s, paths[p], t, NONE) != OK) {
                        fprintf(stderr, "FAIL %s %s ranks=%zu length=%zu batches=%zu\n",
                                paths[p]->name, labels[t], n, s.length, s.batches);
                        exit(EXIT_FAILURE);
                    }
                    replicas_checked += n;
                }
                ++cases;
                digest = (digest ^ s.digest) * UINT64_C(1099511628211);
                release(&s);
            }
        }
        for (size_t p = 0; p < count; ++p)
            killed += mutations(paths[p], t);
    }
    /* Pin the corpus as well as comparing every computed output bit. */
    require(digest == UINT64_C(0xe14ea08904a72505), "corpus checksum");
    require(killed == count * 19, "mutation coverage");
    printf("native PASS cases=%zu engines=%zu rank_vectors=%zu differing_bits=0 "
           "mutations_killed=%zu checksum=%016" PRIx64 "\n",
           cases, count, replicas_checked, killed, digest);
}

enum { TRIALS = 7, REPEATS = 1024 };

static double measure(const struct sample *s, const struct engine *e, enum task t)
{
    clock_t start = clock();
    for (int i = 0; i < REPEATS; ++i) {
        reduce[t](s, e, NONE);
        allgather(s, e, NONE);
    }
    clock_t stop = clock();
    require(start != (clock_t)-1 && stop > start, "process timer");
    require(replicas(s, NONE) == OK, "timed parity");
    return 1e6 * (double)(stop - start) / (CLOCKS_PER_SEC * (double)REPEATS);
}

static int compare(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void benchmark(const struct engine **paths, size_t count)
{
    printf("median CPU time per collective, %d trials x %d repeats\n", TRIALS, REPEATS);
    for (enum task t = RING; t <= BUCKETS; ++t) {
        struct sample s = prepare(8, 2048, t == RING ? 1 : 4);
        double times[3][TRIALS];
        for (size_t p = 0; p < count; ++p)
            require(verify(&s, paths[p], t, NONE) == OK, "benchmark warmup");
        for (size_t i = 0; i < TRIALS; ++i)
            for (size_t j = 0; j < count; ++j) {
                size_t p = (i + j) % count;
                times[p][i] = measure(&s, paths[p], t);
            }
        for (size_t p = 0; p < count; ++p) {
            qsort(times[p], TRIALS, sizeof(double), compare);
            double us = times[p][TRIALS / 2];
            printf("%s ranks=%zu length=%zu batches=%zu %s %.3f us %.2fx\n",
                   labels[t], s.n, s.length, s.batches, paths[p]->name,
                   us, times[0][TRIALS / 2] / us);
        }
        release(&s);
    }
}

int main(int argc, char **argv)
{
    const struct engine *paths[3];
    size_t count;
    const struct engine *selected = dispatch(paths, &count);
    printf("dispatch=%s\n", selected->name);
    if (argc == 1)
        check(paths, count);
    else if (argc == 2 && strcmp(argv[1], "--bench") == 0)
        benchmark(paths, count);
    else {
        fputs("usage: verify [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
