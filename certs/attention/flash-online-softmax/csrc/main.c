/* Strict row reader, independent flat verifier and single-thread benchmark. */
#include "merge.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct buffer {
    int32_t scores[SM_MAX_ROWS];
    uint8_t active[SM_MAX_ROWS];
    int32_t values[SM_MAX_ROWS * SM_MAX_DIM];
};

static const char *const names[] = { "scalar", "avx2", "avx512f" };
static const size_t tiles[] = { 1, 2, 3, 4, 5, 8, 16, 0 };

/* Parse one canonical decimal field with its required delimiter. */
static int number(int32_t *out, int32_t min, int32_t max, int delim)
{
    int c = getchar();
    int negative = c == '-';
    if (negative) c = getchar();
    if (c == '0' && (negative || min > 0)) return 0;
    if (c < '0' || c > '9') return 0;
    int64_t value = c - '0';
    while ((c = getchar()) != delim) {
        if (!value || c < '0' || c > '9') return 0;
        value = 10 * value + (c - '0');
        if (value > INT32_MAX) return 0;
    }
    if (negative) value = -value;
    if (value < min || value > max) return 0;
    *out = (int32_t)value;
    return 1;
}

static int read_row(struct buffer *b, struct sm_row *row)
{
    int32_t n, d, active;
    if (!number(&n, 1, SM_MAX_ROWS, ' ') || !number(&d, 1, SM_MAX_DIM, ' '))
        return 0;
    for (int32_t j = 0; j < n; ++j) {
        if (!number(b->scores + j, -SM_SCORE_LIMIT, SM_SCORE_LIMIT, ' ') ||
            !number(&active, 0, 1, ' ')) return 0;
        b->active[j] = (uint8_t)active;
        for (int32_t k = 0; k < d; ++k) {
            int last = (j == n - 1 && k == d - 1);
            if (!number(b->values + j*d + k, -SM_VALUE_LIMIT, SM_VALUE_LIMIT,
                        last ? '\n' : ' ')) return 0;
        }
    }
    *row = (struct sm_row){ (size_t)n, (size_t)d, b->scores, b->active, b->values };
    return 1;
}

/* No tiles, dispatch or rescaling. This also bounds every shift count. */
static int reference(const struct sm_row *r, struct sm_summary *s)
{
    *s = (struct sm_summary){ .m = SM_EMPTY };
    for (size_t j = 0; j < r->n; ++j)
        if (r->active[j] && r->scores[j] > s->m)
            s->m = r->scores[j];
    for (size_t j = 0; j < r->n; ++j) {
        if (!r->active[j]) continue;
        int32_t gap = s->m - r->scores[j];
        if (gap > SM_BITS) return 0;
        int64_t w = (INT64_C(1) << SM_BITS) >> gap;
        s->ell += w;
        for (size_t k = 0; k < r->d; ++k)
            s->o[k] += w * r->values[j*r->d + k];
    }
    return 1;
}

static int equal(const struct sm_summary *a, const struct sm_summary *b, size_t d)
{
    return a->m == b->m && a->ell == b->ell &&
           !memcmp(a->o, b->o, d * sizeof(*a->o));
}

static int verify(const struct sm_row *r, size_t index)
{
    struct sm_summary ref, result;
    if (!reference(r, &ref)) return 0;
    for (int isa = SM_SCALAR; isa <= SM_AVX512F; ++isa) {
        if (!sm_supported(isa)) continue;
        for (size_t i = 0; i < sizeof tiles / sizeof *tiles; ++i) {
            for (int tree = SM_LINEAR; tree <= SM_SPLIT; ++tree) {
                if (!sm_reduce(r, tiles[i], tree, isa, &result) ||
                    !equal(&ref, &result, r->d)) return 0;
                printf("%zu %s %zu %s %" PRId32 " %" PRId64, index, names[isa],
                       tiles[i], tree == SM_LINEAR ? "linear" : "split",
                       result.m, result.ell);
                for (size_t k = 0; k < r->d; ++k)
                    printf(" %" PRId64, result.o[k]);
                putchar('\n');
            }
        }
    }
    return !ferror(stdout);
}

static int verify_stream(struct buffer *b)
{
    struct sm_row row;
    size_t index = 0;
    int c;
    while ((c = getchar()) != EOF) {
        if (ungetc(c, stdin) == EOF || !read_row(b, &row) || !verify(&row, index)) {
            fprintf(stderr, "invalid input or result at row %zu\n", index);
            return 0;
        }
        ++index;
    }
    return index != 0 && !ferror(stdin);
}

static int selftest(struct buffer *b)
{
    struct sm_row r = { 2, 1, b->scores, b->active, b->values };
    struct sm_summary out = { .m = 123 };
    b->active[0] = b->active[1] = 1;
    b->scores[0] = -SM_SCORE_LIMIT;
    b->scores[1] = -SM_SCORE_LIMIT + SM_BITS + 1;
    b->values[0] = -SM_VALUE_LIMIT;
    b->values[1] = SM_VALUE_LIMIT;
    if (sm_reduce(&r, 1, SM_LINEAR, SM_AUTO, &out)) return 0;
    --b->scores[1];
    b->active[0] = 2;
    if (sm_reduce(&r, 1, SM_LINEAR, SM_AUTO, &out)) return 0;
    b->active[0] = 1;
    --b->values[0];
    if (sm_reduce(&r, 1, SM_LINEAR, SM_AUTO, &out)) return 0;
    ++b->values[0];
    --b->scores[0];
    if (sm_reduce(&r, 1, SM_LINEAR, SM_AUTO, &out)) return 0;
    ++b->scores[0];
    r.n = SM_MAX_ROWS + 1;
    if (sm_reduce(&r, 1, SM_LINEAR, SM_AUTO, &out)) return 0;
    r.n = 2;
    r.d = 0;
    if (sm_reduce(&r, 1, SM_LINEAR, SM_AUTO, &out)) return 0;
    r.d = 1;
    if (sm_reduce(NULL, 1, SM_LINEAR, SM_AUTO, &out) ||
        sm_reduce(&r, 1, SM_LINEAR, SM_AUTO, NULL) ||
        sm_reduce(&r, 1, 99, SM_AUTO, &out) ||
        sm_reduce(&r, 1, SM_LINEAR, 99, &out) || out.m != 123) return 0;
    if (!sm_reduce(&r, 1, SM_SPLIT, SM_AUTO, &out) ||
        out.ell != (INT64_C(1) << SM_BITS) + 1 ||
        out.o[0] != SM_VALUE_LIMIT * (out.ell - 2)) return 0;

    /* Deepest split tree and tightest magnitude bound, both signs. */
    r.n = SM_MAX_ROWS;
    r.d = SM_MAX_DIM;
    for (size_t j = 0; j < r.n; ++j) {
        b->scores[j] = SM_SCORE_LIMIT;
        b->active[j] = 1;
        for (size_t k = 0; k < r.d; ++k)
            b->values[j*r.d + k] = k % 2 ? -SM_VALUE_LIMIT : SM_VALUE_LIMIT;
    }
    for (int isa = SM_SCALAR; isa <= SM_AUTO; ++isa) {
        int ok = sm_reduce(&r, 1, SM_SPLIT, isa, &out);
        if (ok != sm_supported(isa)) return 0;
        if (!ok) continue;
        if (out.m != SM_SCORE_LIMIT || out.ell != (INT64_C(1) << 36)) return 0;
        for (size_t k = 0; k < r.d; ++k)
            if (out.o[k] != out.ell * b->values[k]) return 0;
    }
    /* Check vector lanes and the scalar remainder, including INT32_MIN. */
    r.n = 1;
    r.d = 17;
    for (int isa = SM_SCALAR; isa <= SM_AUTO; ++isa) {
        if (!sm_supported(isa)) continue;
        for (size_t k = 0; k < r.d; ++k) {
            int32_t saved = b->values[k];
            b->values[k] = INT32_MIN;
            if (sm_reduce(&r, 1, SM_LINEAR, isa, &out)) return 0;
            b->values[k] = SM_VALUE_LIMIT + 1;
            if (sm_reduce(&r, 1, SM_LINEAR, isa, &out)) return 0;
            b->values[k] = saved;
        }
    }
    puts("native bounds and dispatch OK");
    return 1;
}

static uint64_t checksum(const struct sm_summary *s, size_t d)
{
    uint64_t hash = (uint64_t)s->m ^ (uint64_t)s->ell;
    for (size_t k = 0; k < d; ++k)
        hash = hash * UINT64_C(1099511628211) ^ (uint64_t)s->o[k];
    return hash;
}

static int bench(struct buffer *b)
{
    enum { SAMPLES = 7, REPEATS = 256, TILE = 8 };
    struct sm_row r = { 2048, 128, b->scores, b->active, b->values };
    struct sm_summary ref, out;
    for (size_t j = 0; j < r.n; ++j) {
        b->scores[j] = (int32_t)((17*j + j/8) % 25) - 12;
        b->active[j] = 1;
        for (size_t k = 0; k < r.d; ++k)
            b->values[j*r.d + k] = (int32_t)((j*31 + k*7) % 101) - 50;
    }
    if (!reference(&r, &ref)) return 0;
    printf("n=%zu d=%zu tile=%d tree=linear samples=%d repeats=%d\n",
           r.n, r.d, TILE, SAMPLES, REPEATS);
    double baseline = 0;
    for (int isa = SM_SCALAR; isa <= SM_AVX512F; ++isa) {
        if (!sm_supported(isa)) continue;
        if (!sm_reduce(&r, TILE, SM_LINEAR, isa, &out) || !equal(&ref, &out, r.d))
            return 0;
        double times[SAMPLES];
        for (size_t i = 0; i < SAMPLES; ++i) {
            clock_t start = clock();
            for (size_t j = 0; j < REPEATS; ++j)
                if (!sm_reduce(&r, TILE, SM_LINEAR, isa, &out)) return 0;
            clock_t end = clock();
            if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start ||
                !equal(&ref, &out, r.d)) return 0;
            double time = (double)(end - start) / CLOCKS_PER_SEC;
            size_t pos = i;
            while (pos && times[pos-1] > time) {
                times[pos] = times[pos-1];
                --pos;
            }
            times[pos] = time;
        }
        double median = times[SAMPLES/2];
        if (isa == SM_SCALAR) baseline = median;
        printf("%s median_ms=%.3f Mtoken/s=%.3f speedup=%.3fx checksum=%016" PRIx64 "\n",
               names[isa], median * 1000, (double)r.n * REPEATS / (1e6 * median),
               baseline / median, checksum(&out, r.d));
    }
    return 1;
}

int main(int argc, char **argv)
{
    int ok = 0;
    if (argc == 2 && !strcmp(argv[1], "--isas")) {
        for (int isa = SM_SCALAR; isa <= SM_AVX512F; ++isa)
            if (sm_supported(isa)) printf("%s%s", isa ? " " : "", names[isa]);
        putchar('\n');
        ok = 1;
    } else if (argc == 2) {
        struct buffer *b = malloc(sizeof *b);
        if (!b) return EXIT_FAILURE;
        if (!strcmp(argv[1], "--verify")) ok = verify_stream(b);
        else if (!strcmp(argv[1], "--selftest")) ok = selftest(b);
        else if (!strcmp(argv[1], "--bench")) ok = bench(b);
        free(b);
    }
    if (!ok) {
        fputs("failed: expected --isas, --verify, --selftest or --bench and valid input\n",
              stderr);
        return EXIT_FAILURE;
    }
    return fflush(stdout) == 0 && !ferror(stdout) ? EXIT_SUCCESS : EXIT_FAILURE;
}
