#include "engine.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    Table t;
    Audit scratch;
    uint32_t *waste;
    int64_t total;
    size_t tokens;
} Batch;

typedef struct {
    Input x;
    Output expected, got;
} Attention;

static uint32_t seed = 0x12c0ffeeu;
static unsigned mutations;

static void require(bool ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", what);
        exit(EXIT_FAILURE);
    }
}

static void *buffer(size_t n, size_t bytes)
{
    void *p = calloc(n ? n : 1, bytes);
    require(p != NULL, "allocation");
    return p;
}

static uint32_t next(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

static int32_t coord(void)
{
    return (int32_t)(next() % (2 * MAX_COORD + 1)) - MAX_COORD;
}

static Batch make_batch(uint32_t rows, uint32_t b, bool share, bool extremes)
{
    Batch f = {0};
    Table *t = &f.t;
    t->rows = rows;
    t->block_size = b;
    t->start = buffer(rows + 1, sizeof(uint32_t));
    t->length = buffer(rows, sizeof(uint32_t));
    f.waste = buffer(rows, sizeof(uint32_t));
    f.scratch.waste = buffer(rows, sizeof(uint32_t));

    uint32_t shared = 0;
    for (uint32_t s = 0; s < rows; ++s) {
        uint32_t n = s % (3 * b + 1);
        if (s < 2)
            n = extremes ? MAX_LENGTH : 2 * b + 1;
        if (share && n >= b)
            ++shared;
        t->length[s] = n;
        f.tokens += n;
        t->entries += n / b + (n % b != 0);
        t->start[s + 1] = t->entries;
        uint32_t padded = n;
        while (padded % b)
            ++padded;
        f.waste[s] = padded - n;
        f.total += f.waste[s];
    }
    /* Assign one common full prefix block and reserve disjoint private
       blocks for every other entry. A permutation hides this ordering. */
    const uint32_t live = t->entries - shared + (shared != 0);
    t->blocks = live + 17;
    t->free_count = 17;
    t->page = buffer(t->entries, sizeof(uint32_t));
    t->refs = buffer(t->blocks, sizeof(uint32_t));
    t->is_free = buffer(t->blocks, sizeof(uint32_t));
    f.scratch.counts = buffer(t->blocks, sizeof(uint32_t));
    uint32_t *perm = buffer(t->blocks, sizeof(uint32_t));
    for (uint32_t p = 0; p < t->blocks; ++p) {
        uint32_t j = next() % (p + 1);
        perm[p] = perm[j];
        perm[j] = p;
    }
    for (uint32_t j = 0; j < t->blocks; ++j) {
        t->refs[perm[j]] = j < live;
        t->is_free[perm[j]] = j >= live;
    }
    if (shared)
        t->refs[perm[0]] = shared;
    uint32_t fresh = shared != 0;
    for (uint32_t s = 0; s < rows; ++s) {
        for (uint32_t i = t->start[s]; i < t->start[s + 1]; ++i) {
            const bool common = share && t->length[s] >= b && i == t->start[s];
            t->page[i] = common ? perm[0] : perm[fresh++];
        }
    }
    require(fresh == live, "fixture block count");
    free(perm);
    return f;
}

static void drop_batch(Batch *f)
{
    free(f->t.start);
    free(f->t.length);
    free(f->t.page);
    free(f->t.refs);
    free(f->t.is_free);
    free(f->waste);
    free(f->scratch.waste);
    free(f->scratch.counts);
}

static Output output(const Batch *f, uint32_t d)
{
    return (Output){
        buffer(f->tokens, sizeof(int32_t)),
        buffer(f->t.rows * d, sizeof(int64_t)),
        buffer(f->t.rows, sizeof(int64_t))
    };
}

/* Independent dense oracle. No page ids, padding, SIMD or narrow products. */
static void dense(const uint32_t *length, uint32_t rows, uint32_t d, const int32_t *q,
                  const int32_t *k, const int32_t *v, Output y)
{
    size_t i = 0;
    for (uint32_t s = 0; s < rows; ++s) {
        for (uint32_t t = 0; t < length[s]; ++t, ++i) {
            int64_t dot = 0;
            for (uint32_t j = 0; j < d; ++j)
                dot += (int64_t)q[s * d + j] * k[i * d + j];
            y.score[i] = (int32_t)dot;
            const int64_t mass = dot * dot + 1;
            y.denominator[s] += mass;
            for (uint32_t j = 0; j < d; ++j)
                y.numerator[s * d + j] += v[i * d + j] * mass;
        }
    }
}

static Attention make_attention(const Batch *f, uint32_t d)
{
    const Table *t = &f->t;
    const uint32_t b = t->block_size;
    const size_t size = (size_t)t->blocks * b * d;
    Attention a = {
        {d, buffer(t->rows * d, sizeof(int32_t)), buffer(size, sizeof(int32_t)),
         buffer(size, sizeof(int32_t))},
        output(f, d), output(f, d)
    };
    int32_t *k = buffer(f->tokens * d, sizeof(int32_t));
    int32_t *v = buffer(f->tokens * d, sizeof(int32_t));
    for (uint32_t j = 0; j < t->rows * d; ++j)
        a.x.q[j] = j < 2 * d ? MAX_COORD : coord();
    for (size_t j = 0; j < f->tokens * d; ++j) {
        if (j < (size_t)(t->length[0] + t->length[1]) * d) {
            k[j] = v[j] = j < (size_t)t->length[0] * d ? MAX_COORD : -MAX_COORD;
        } else {
            k[j] = coord();
            v[j] = coord();
        }
    }
    dense(t->length, t->rows, d, a.x.q, k, v, a.expected);

    /* Scatter the dense fixture by token. Leave nonzero padding in all holes. */
    for (size_t j = 0; j < size; ++j) {
        a.x.k[j] = -1;
        a.x.v[j] = 1;
    }
    size_t pos = 0;
    for (uint32_t s = 0; s < t->rows; ++s) {
        for (uint32_t i = 0; i < t->length[s]; ++i, ++pos) {
            const uint32_t p = t->page[t->start[s] + i / b];
            require(p < t->blocks && t->refs[p] == 1, "private KV fixture");
            const size_t j = ((size_t)p * b + i % b) * d;
            memcpy(a.x.k + j, k + pos * d, d * sizeof(int32_t));
            memcpy(a.x.v + j, v + pos * d, d * sizeof(int32_t));
        }
    }
    free(k);
    free(v);
    return a;
}

static void drop_attention(Attention *a)
{
    free(a->x.q);
    free(a->x.k);
    free(a->x.v);
    free(a->got.score);
    free(a->got.numerator);
    free(a->got.denominator);
    free(a->expected.score);
    free(a->expected.numerator);
    free(a->expected.denominator);
}

static bool audit_matches(const Engine *e, Batch *f)
{
    f->scratch.total = -1;
    memset(f->scratch.waste, 0xff, f->t.rows * sizeof(uint32_t));
    memset(f->scratch.counts, 0xff, f->t.blocks * sizeof(uint32_t));
    return e->audit(&f->t, &f->scratch) && f->scratch.total == f->total
        && !memcmp(f->scratch.waste, f->waste, f->t.rows * sizeof(uint32_t))
        && !memcmp(f->scratch.counts, f->t.refs, f->t.blocks * sizeof(uint32_t));
}

static bool outputs_match(const Batch *f, const Attention *a)
{
    return !memcmp(a->got.score, a->expected.score, f->tokens * sizeof(int32_t))
        && !memcmp(a->got.numerator, a->expected.numerator,
                   f->t.rows * a->x.dim * sizeof(int64_t))
        && !memcmp(a->got.denominator, a->expected.denominator, f->t.rows * sizeof(int64_t));
}

static bool attention_matches(const Engine *e, const Batch *f, Attention *a)
{
    /* A skipped store must not inherit a valid output from an earlier path. */
    memset(a->got.score, 0xa5, f->tokens * sizeof(int32_t));
    memset(a->got.numerator, 0xa5, f->t.rows * a->x.dim * sizeof(int64_t));
    memset(a->got.denominator, 0xa5, f->t.rows * sizeof(int64_t));
    attend(e, &f->t, &a->x, &a->got);
    return outputs_match(f, a);
}

static void bad_table(const Engine *e, Batch *f, uint32_t *field, uint32_t bad)
{
    const uint32_t saved = *field;
    *field = bad;
    require(!e->audit(&f->t, &f->scratch), "missed table mutation");
    *field = saved;
    ++mutations;
}

static void audit_faults(const Engine *e, Batch *f)
{
    Table *t = &f->t;
    bad_table(e, f, &t->free_count, 0);
    bad_table(e, f, &t->block_size, 3);
    bad_table(e, f, t->start, 1);
    bad_table(e, f, t->start + t->rows, t->entries - 1);
    bad_table(e, f, t->refs + t->page[0], t->refs[t->page[0]] - 1);
    for (uint32_t lane = 0; lane <= 16; ++lane) {
        const uint32_t i = lane == 16 ? t->entries - 1 : lane;
        const uint32_t p = lane == 16 ? t->blocks - 1 : lane;
        const uint32_t s = lane == 16 ? t->rows - 1 : lane;
        bad_table(e, f, t->page + i, lane % 2 ? t->blocks : UINT32_MAX);
        bad_table(e, f, t->refs + p, t->refs[p] + 1);
        bad_table(e, f, t->is_free + p, 1 - t->is_free[p]);
        bad_table(e, f, t->length + s, UINT32_MAX);
        bad_table(e, f, t->start + s + 1, t->start[s + 1] + 1);
    }
    /* Same page count, different internal waste. The shape is still valid. */
    ++t->length[1];
    require(e->audit(t, &f->scratch) && f->scratch.total == f->total - 1
            && f->scratch.waste[1] == f->waste[1] - 1, "incorrect waste delta");
    require(!audit_matches(e, f), "missed waste mutation");
    --t->length[1];
    ++mutations;
    require(audit_matches(e, f), "restored table");
}

static void attention_faults(const Engine *e, Batch *f, Attention *a)
{
    Table *t = &f->t;
    const uint32_t d = a->x.dim;
    const size_t slot = (size_t)t->page[0] * t->block_size * d;
    for (uint32_t j = 0; j < d; ++j) {
        int32_t *fields[] = {a->x.q + j, a->x.k + slot + j, a->x.v + slot + j};
        for (unsigned i = 0; i < 3; ++i) {
            --*fields[i];
            require(!attention_matches(e, f, a), "missed coordinate mutation");
            ++*fields[i];
            ++mutations;
        }
    }
    /* A permutation of two live pages preserves the full histogram. */
    const uint32_t second = t->start[1], p = t->page[0], q = t->page[second];
    bad_table(e, f, t->page, q);
    t->page[0] = q;
    t->page[second] = p;
    require(audit_matches(e, f) && !attention_matches(e, f, a), "missed live page swap");
    ++mutations;
    t->page[0] = p;
    t->page[second] = q;
    require(attention_matches(e, f, a), "restored attention");
    a->got.score[f->tokens - 1] ^= 1;
    require(!outputs_match(f, a), "missed score mutation");
    a->got.score[f->tokens - 1] ^= 1;
    a->got.numerator[t->rows * d - 1] ^= INT64_C(1) << 40;
    require(!outputs_match(f, a), "missed numerator mutation");
    a->got.numerator[t->rows * d - 1] ^= INT64_C(1) << 40;
    a->got.denominator[0] ^= 1;
    require(!outputs_match(f, a), "missed denominator mutation");
    a->got.denominator[0] ^= 1;
    mutations += 3;
    require(audit_matches(e, f) && attention_matches(e, f, a), "restored outputs");
}

static void verify(const Engine *all, unsigned n)
{
    const uint32_t dims[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                             31, 32, 33, 63, 64, 65, 127, 128};
    unsigned batches = 0, large = 0;
    uint64_t tokens = 0, outputs = 0, rows = 0, entries = 0;
    for (uint32_t b = 4; b <= 32; b *= 2) {
        for (unsigned j = 0; j < sizeof(dims) / sizeof(*dims); ++j) {
            const uint32_t d = dims[j];
            Batch f = make_batch(67 + b, b, false, d == MAX_DIM);
            Attention a = make_attention(&f, d);
            for (unsigned i = 0; i < n; ++i) {
                require(audit_matches(all + i, &f), "private table mismatch");
                require(attention_matches(all + i, &f, &a), "dense attention mismatch");
                if (d == 33)
                    attention_faults(all + i, &f, &a);
            }
            ++batches;
            rows += f.t.rows;
            entries += f.t.entries;
            tokens += f.tokens;
            outputs += f.t.rows * d;
            drop_attention(&a);
            drop_batch(&f);
        }
        Batch f = make_batch(MAX_ROWS - 5, b, true, false);
        for (unsigned i = 0; i < n; ++i) {
            require(audit_matches(all + i, &f), "shared table mismatch");
            audit_faults(all + i, &f);
        }
        ++large;
        rows += f.t.rows;
        entries += f.t.entries;
        drop_batch(&f);
    }
    printf("native paths=");
    for (unsigned i = 0; i < n; ++i)
        printf("%s%s", i ? "," : "", all[i].name);
    printf(" dispatch=%s private_batches=%u shared_batches=%u rows=%" PRIu64
           " entries=%" PRIu64 " scores=%" PRIu64 " value_components=%" PRIu64
           " differing_bits=0 rejected_mutations=%u\n",
           all[n - 1].name, batches, large, rows, entries, tokens, outputs, mutations);
}

enum { SAMPLES = 7 };

static double median(double x[SAMPLES])
{
    for (unsigned i = 1; i < SAMPLES; ++i) {
        const double v = x[i];
        unsigned j = i;
        while (j && x[j - 1] > v) {
            x[j] = x[j - 1];
            --j;
        }
        x[j] = v;
    }
    return x[SAMPLES / 2];
}

static void benchmark(const Engine *all, unsigned n, bool gather)
{
    Batch f = make_batch(gather ? 128 : MAX_ROWS - 5, 16, !gather, false);
    Attention a = {0};
    if (gather)
        a = make_attention(&f, MAX_DIM);
    const unsigned reps = gather ? 64 : 48;
    double times[3][SAMPLES];
    for (unsigned i = 0; i < n; ++i) {
        require(audit_matches(all + i, &f), "benchmark audit");
        if (gather)
            require(attention_matches(all + i, &f, &a), "benchmark attention");
    }
    for (unsigned run = 0; run < SAMPLES; ++run) {
        for (unsigned j = 0; j < n; ++j) {
            const unsigned i = (run + j) % n;
            const Engine *e = all + i;
            const clock_t begin = clock();
            if (gather) {
                for (unsigned rep = 0; rep < reps; ++rep)
                    attend(e, &f.t, &a.x, &a.got);
            } else {
                for (unsigned rep = 0; rep < reps; ++rep)
                    require(e->audit(&f.t, &f.scratch), "timed audit");
            }
            const clock_t end = clock();
            require(begin != (clock_t)-1 && end != (clock_t)-1 && end > begin, "clock");
            times[i][run] = 1e6 * (double)(end - begin) / CLOCKS_PER_SEC / reps;
            require(gather ? outputs_match(&f, &a) : f.scratch.total == f.total,
                    "benchmark output");
        }
    }
    printf("bench %s rows=%u entries=%u", gather ? "attention" : "audit", f.t.rows, f.t.entries);
    if (gather)
        printf(" tokens=%zu dim=%u", f.tokens, a.x.dim);
    printf(" B=%u samples=%d repeats=%u", f.t.block_size, SAMPLES, reps);
    const double base = median(times[0]);
    for (unsigned i = 0; i < n; ++i) {
        const double us = median(times[i]);
        printf(" %s=%.3fus(%.3fx)", all[i].name, us, base / us);
    }
    putchar('\n');
    if (gather)
        drop_attention(&a);
    drop_batch(&f);
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0)) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    Engine all[3];
    const unsigned n = engines(all);
    verify(all, n);
    if (argc == 2) {
        benchmark(all, n, true);
        benchmark(all, n, false);
    }
    return EXIT_SUCCESS;
}
