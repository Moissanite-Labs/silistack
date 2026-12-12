#include "engine.h"

#include <ctype.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

enum { MAX_CASES = 512, TEST_CASES = MAX_TOKENS + 3 };

static bool valid(const struct batch *b)
{
    const size_t n = b->n;
    if (!n || n > MAX_TOKENS || !b->steps || b->steps > MAX_STEPS ||
        !b->dims || b->dims > MAX_DIMS)
        return false;
    size_t free_slots = 0;
    for (size_t i = 0; i < n; ++i) {
        if (b->pin[i] < 0 || b->pin[i] > 1 || b->keep[i] < 0 || b->keep[i] > 1)
            return false;
        free_slots += !b->pin[i];
    }
    int64_t denom = 0, kept = 0;
    for (size_t t = 0; t < b->steps; ++t) {
        int64_t total = 0;
        kept = 0;
        for (size_t i = 0; i < n; ++i) {
            const int64_t w = b->weights[t * n + i];
            if (w < 0 || w > MAX_MASS)
                return false;
            total += w;
            if (b->keep[i])
                kept += w;
        }
        if (!total || total > MAX_MASS || (t && total != denom))
            return false;
        denom = total;
    }
    for (size_t i = 0; i < b->dims * n; ++i)
        if (b->values[i] < -MAX_ABS_VALUE || b->values[i] > MAX_ABS_VALUE)
            return false;
    return free_slots && kept;
}

/* Independent oracle: reverse order for ties and direct pairwise differences
 * between the kept and evicted sets. Absolute sum <= 8192 D^2 / 4. */
static void oracle(const struct batch *b, struct result *r)
{
    const size_t n = b->n;
    const int64_t *w = b->weights + (b->steps - 1) * n;
    r->kept = r->evicted = 0;
    int64_t low = INT64_MAX;
    for (size_t end = n; end > 0; --end) {
        const size_t i = end - 1;
        r->score[i] = 0;
        for (size_t j = i; j < n * b->steps; j += n)
            r->score[i] += b->weights[j];
        if (!b->pin[i] && r->score[i] <= low) {
            r->victim = (int64_t)i;
            low = r->score[i];
        }
        if (b->keep[i])
            r->kept += w[i];
        else
            r->evicted += w[i];
    }
    for (size_t k = 0; k < b->dims; ++k) {
        const int64_t *v = b->values + n * k;
        int64_t delta = 0;
        for (size_t i = 0; i < n; ++i)
            if (b->keep[i])
                for (size_t j = 0; j < n; ++j)
                    if (!b->keep[j])
                        delta += w[i] * w[j] * (v[i] - v[j]);
        r->residual[k] = delta;
    }
}

static const char *difference(const struct batch *b, const struct result *x,
                              const struct result *y)
{
    if (memcmp(x->score, y->score, sizeof(int64_t) * b->n))
        return "score";
    if (x->victim != y->victim)
        return "victim";
    if (x->kept != y->kept)
        return "kept";
    if (x->evicted != y->evicted)
        return "evicted";
    if (memcmp(x->residual, y->residual, sizeof(int64_t) * b->dims))
        return "residual";
    return NULL;
}

/* Parse a signed decimal int64_t without relying on out-of-range scanf. */
static int nonspace(FILE *f)
{
    int c;
    do {
        c = fgetc(f);
    } while (isspace(c));
    return c;
}

static bool number(FILE *f, int64_t *out)
{
    int c = nonspace(f);
    const bool neg = c == '-';
    if (neg || c == '+')
        c = fgetc(f);
    if (!isdigit(c))
        return false;
    const uint64_t limit = (uint64_t)INT64_MAX + neg;
    uint64_t x = 0;
    do {
        const unsigned digit = (unsigned)(c - '0');
        if (x > (limit - digit) / 10)
            return false;
        x = x * 10 + digit;
        c = fgetc(f);
    } while (isdigit(c));
    if (c != EOF && !isspace(c))
        return false;
    *out = x > INT64_MAX ? INT64_MIN : (neg ? -(int64_t)x : (int64_t)x);
    return true;
}

static bool extent(FILE *f, size_t *out, int64_t limit)
{
    int64_t x;
    if (!number(f, &x) || x < 1 || x > limit)
        return false;
    *out = (size_t)x;
    return true;
}

static bool array(FILE *f, int64_t *out, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        if (!number(f, &out[i]))
            return false;
    return true;
}

static bool record(FILE *f, struct batch *b, struct result *r)
{
    return extent(f, &b->n, MAX_TOKENS) && extent(f, &b->steps, MAX_STEPS) &&
           extent(f, &b->dims, MAX_DIMS) &&
           array(f, b->pin, b->n) && array(f, b->keep, b->n) &&
           array(f, b->weights, b->n * b->steps) &&
           array(f, b->values, b->n * b->dims) &&
           array(f, r->score, b->n) && number(f, &r->victim) &&
           number(f, &r->kept) && number(f, &r->evicted) &&
           array(f, r->residual, b->dims);
}

static void fixture(struct batch *b, size_t id)
{
    memset(b, 0, sizeof(*b));
    if (id <= MAX_TOKENS) {
        const size_t n = b->n = id;
        b->steps = 1 + (13 * id) % MAX_STEPS;
        b->dims = 1 + id % MAX_DIMS;
        for (size_t i = 0; i < n; ++i) {
            b->pin[i] = n > 1 && i % 11 == 0;
            b->keep[i] = i % 3 != 1;
            for (size_t t = 0; t < b->steps; ++t)
                b->weights[t * n + (i + t) % n] = 1 + (int64_t)((769 * i + 91 * n) % 3719);
        }
        for (size_t j = 0; j < n * b->dims; ++j)
            b->values[j] = (int64_t)((j * 647 + n * 37) % 8193) - 4096;
    } else if (id == MAX_TOKENS + 1) {
        /* Maximum score in lane zero, sole unpinned slot at index 256. */
        b->n = MAX_TOKENS;
        b->steps = MAX_STEPS;
        b->dims = 1;
        for (size_t i = 0; i + 1 < b->n; ++i)
            b->pin[i] = 1;
        b->keep[0] = 1;
        b->values[0] = -MAX_ABS_VALUE;
        for (size_t t = 0; t < b->steps; ++t)
            b->weights[t * b->n] = MAX_MASS;
    } else if (id == MAX_TOKENS + 2) {
        /* Opposite values attain both signs of the largest residual. */
        b->n = 17;
        b->steps = 1;
        b->dims = 2;
        b->keep[1] = 1;
        b->weights[1] = b->weights[9] = MAX_MASS / 2;
        b->values[1] = b->values[26] = MAX_ABS_VALUE;
        b->values[9] = b->values[18] = -MAX_ABS_VALUE;
    } else {
        /* Tied scores across lanes and a pinned prefix. */
        b->n = 32;
        b->steps = b->dims = 1;
        for (size_t i = 0; i < b->n; ++i) {
            b->pin[i] = i < 10;
            b->keep[i] = i < 12;
            b->weights[i] = MAX_MASS / 32;
        }
    }
}

static bool inject(const struct batch *b, const struct result *expected,
                   struct result *r, size_t id, size_t *mutations)
{
    int64_t *fields[] = {r->score, &r->victim, &r->kept, &r->evicted, r->residual};
    const size_t sizes[] = {b->n, 1, 1, 1, b->dims};
    for (size_t j = 0; j < sizeof fields / sizeof *fields; ++j) {
        for (size_t i = 0; i < sizes[j]; ++i) {
            const int64_t bit = INT64_C(1) << ((id + i + 11 * j) % 63);
            fields[j][i] ^= bit;
            if (!difference(b, expected, r))
                return false;
            fields[j][i] ^= bit;
            ++*mutations;
        }
    }
    return true;
}

static int verify(FILE *f, const struct engine *engines, size_t count)
{
    size_t records = TEST_CASES, mutations = 0;
    if (f && !extent(f, &records, MAX_CASES)) {
        fputs("REJECT record count\n", stderr);
        return 1;
    }
    struct batch b;
    for (size_t id = 1; id <= records; ++id) {
        struct result expected = {0}, claim;
        if (!f)
            fixture(&b, id);
        if ((f && !record(f, &b, &claim)) || !valid(&b)) {
            fprintf(stderr, "REJECT invalid input at record %zu\n", id);
            return 1;
        }
        oracle(&b, &expected);
        const char *diff = f ? difference(&b, &expected, &claim) : NULL;
        if (diff) {
            fprintf(stderr, "REJECT record %zu claimed %s\n", id, diff);
            return 1;
        }
        for (size_t k = 0; k < count; ++k) {
            struct result r;
            memset(&r, 0xa5, sizeof(r));
            engines[k].scores(&b, &r);
            engines[k].mass(&b, &r);
            diff = difference(&b, &expected, &r);
            if (diff) {
                fprintf(stderr, "REJECT record %zu %s %s\n", id, engines[k].name, diff);
                return 1;
            }
            if (!f && !inject(&b, &expected, &r, id, &mutations)) {
                fputs("REJECT undetected fault\n", stderr);
                return 1;
            }
        }
    }
    if (f && nonspace(f) != EOF) {
        fputs("REJECT trailing input\n", stderr);
        return 1;
    }
    if (f && ferror(f))
        return 2;
    printf("native %s records=%zu engines=", f ? "file" : "self-test", records);
    for (size_t k = 0; k < count; ++k)
        printf("%s%s", k ? "," : "", engines[k].name);
    printf(" dispatch=%s differing_bits=0", engines[count - 1].name);
    if (!f)
        printf(" detected_faults=%zu", mutations);
    puts(" PASS");
    return 0;
}

int main(int argc, char **argv)
{
    struct engine engines[MAX_ENGINES];
    const size_t count = available(engines);
    if (argc == 1)
        return verify(NULL, engines, count);
    if (argc == 2 && !strcmp(argv[1], "--bench"))
        return benchmark(engines, count);
    if (argc == 3 && !strcmp(argv[1], "--verify")) {
        FILE *f = fopen(argv[2], "rb");
        if (!f) {
            perror("input");
            return 2;
        }
        const int status = verify(f, engines, count);
        return fclose(f) ? 2 : status;
    }
    fputs("usage: verifier [--bench | --verify FILE]\n", stderr);
    return 2;
}
