#include "engine.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { const char *name; kernel run; } implementation;
static implementation engines[3] = {{"scalar", scalar}};
static int count = 1;

static void dispatch(void)
{
#ifdef PACKED_ENGINES
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = (implementation){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = (implementation){"avx512f", avx512f};
#endif
}

static int64_t max64(int64_t x, int64_t y)
{
    return x > y ? x : y;
}

/* Closed form independent of all three iterative engines. Before the final
 * chunk, compute is constant and memory rises by step each iteration. Sum
 * the first h compute-bound iterations and an arithmetic progression. */
static void predict(const batch *in, int i, int b, int64_t v[METRICS])
{
    const int64_t p = in->arg[P][i], d = in->arg[D][i], a = in->arg[A][i];
    const int64_t w = in->arg[W][i], step = in->arg[K][i] * b;
    const int64_t n = (p - 1) / b, tail = p - n * b;
    const int64_t full = (d + b) * a;
    const int64_t last = max64((d + tail) * a, w + n * step);
    int64_t h = full < w ? 0 : (full - w) / step + 1;
    if (h > n)
        h = n;
    v[LINEAR] = n * b + tail;
    v[KV] = n * (n + 1) / 2 * b;
    v[TTFT] = h * full + (n - h) * w + (n - h) * (n + h - 1) * step / 2 + last;
    v[WORST] = max64(last, full);
    v[TT_OK] = v[TTFT] <= in->arg[TT_CAP][i];
    v[IT_OK] = v[WORST] <= in->arg[IT_CAP][i];
    v[BOTH] = v[TT_OK] && v[IT_OK];
}

static bool matches(const batch *in, const results *ref, const results *got, const char *name)
{
    for (int i = 0; i < LANES; ++i) {
        if (!in->arg[P][i])
            continue;
        if (ref->impossible[i] != got->impossible[i]) {
            if (name)
                fprintf(stderr, "%s lane %d infeasibility mismatch\n", name, i);
            return false;
        }
        for (int b = 1; b <= in->arg[P][i]; ++b)
            for (int f = 0; f < METRICS; ++f)
                if (ref->budget[b][f][i] != got->budget[b][f][i]) {
                    if (name)
                        fprintf(stderr, "%s lane %d budget %d field %d mismatch\n", name, i, b, f);
                    return false;
                }
    }
    return true;
}

/* Check each tick by its position, with no dependency on prior chunk state.
 * A permutation can preserve both TTFT and worst ITL. */
static bool ticks_match(const batch *in, const results *got, const char *name)
{
    for (int i = 0; i < LANES; ++i) {
        const int64_t p = in->arg[P][i];
        int base = 0;
        for (int b = 1; b <= p; ++b) {
            const int64_t last_index = (p - 1) / b;
            const int64_t slope = b * in->arg[K][i];
            for (int j = 0; j <= last_index; ++j) {
                const int64_t n = j == last_index ? p - b * last_index : b;
                const int64_t comp = in->arg[A][i] * (in->arg[D][i] + n);
                const int64_t mem = in->arg[W][i] + j * slope;
                if (got->tick[base + j][i] != max64(comp, mem)) {
                    if (name)
                        fprintf(stderr, "%s lane %d budget %d iteration %d mismatch\n",
                                name, i, b, j + 1);
                    return false;
                }
            }
            base += (LIMIT + b - 1) / b;
        }
    }
    return true;
}

typedef struct { size_t profiles, rows, iterations, impossible; } counts;

static bool check(const batch *in, const results *oracle, counts *stats)
{
    results ref = {0}, got;
    for (int i = 0; i < LANES; ++i) {
        if (!in->arg[P][i])
            continue;
        ++stats->profiles;
        ref.impossible[i] = 1;
        for (int b = 1; b <= in->arg[P][i]; ++b) {
            int64_t v[METRICS];
            predict(in, i, b, v);
            for (int f = 0; f < METRICS; ++f)
                ref.budget[b][f][i] = v[f];
            if (v[BOTH])
                ref.impossible[i] = 0;
            ++stats->rows;
            stats->iterations += (in->arg[P][i] + b - 1) / b;
        }
        stats->impossible += ref.impossible[i];
    }
    if (oracle && !matches(in, &ref, oracle, NULL))
        return false;
    for (int k = 0; k < count; ++k) {
        memset(&got, 0xff, sizeof got);
        engines[k].run(in, &got);
        if (!matches(in, &ref, &got, engines[k].name) ||
            !ticks_match(in, &got, engines[k].name))
            return false;
    }
    return true;
}

static void report(const char *label, counts s)
{
    printf("%s profiles=%zu budgets=%zu iterations=%zu impossible=%zu differing_bits=0\n",
           label, s.profiles, s.rows, s.iterations, s.impossible);
}

/* Canonical unsigned decimal arrays with exactly one LF per record. */
enum { BUDGET = INPUTS, OUTPUT, IMPOSSIBLE = OUTPUT + METRICS, WIDTH };
static int read_row(FILE *file, int64_t row[WIDTH])
{
    int c = fgetc(file);
    if (c == EOF)
        return ferror(file) ? -1 : 0;
    if (c != '[')
        return -1;
    for (int j = 0; j < WIDTH; ++j) {
        c = fgetc(file);
        if (c < '0' || c > '9')
            return -1;
        int64_t value = 0;
        do {
            value = 10 * value + (c - '0');
            if (value > MAX_CAP)
                return -1;
            c = fgetc(file);
        } while (value && c >= '0' && c <= '9');
        row[j] = value;
        if (c != (j == WIDTH - 1 ? ']' : ','))
            return -1;
    }
    return fgetc(file) == '\n' ? 1 : -1;
}

static bool verify_file(FILE *file, counts *stats)
{
    static const int64_t high[INPUTS] = {LIMIT, 128, 65536, 65536, 65536, MAX_CAP, MAX_CAP};
    batch in = {0};
    results oracle = {0};
    int i = 0, b = 1;
    for (;;) {
        int64_t row[WIDTH];
        int status = read_row(file, row);
        if (!status)
            return b == 1 && (!i || check(&in, &oracle, stats)) && stats->profiles > 0;
        if (status < 0 || row[BUDGET] != b || row[IMPOSSIBLE] > 1)
            return false;
        for (int j = 0; j < INPUTS; ++j) {
            if (row[j] < (j < TT_CAP) || row[j] > high[j])
                return false;
            if (b > 1 && in.arg[j][i] != row[j])
                return false;
            in.arg[j][i] = row[j];
        }
        if (b > 1 && oracle.impossible[i] != row[IMPOSSIBLE])
            return false;
        oracle.impossible[i] = row[IMPOSSIBLE];
        for (int j = 0; j < METRICS; ++j)
            oracle.budget[b][j][i] = row[OUTPUT + j];
        if (++b <= row[P])
            continue;
        b = 1;
        if (++i == LANES) {
            if (!check(&in, &oracle, stats))
                return false;
            i = 0;
            memset(&in, 0, sizeof in);
        }
    }
}

/* Each sweep spans all lengths. Include deadlines equal to, immediately
 * above and immediately below an attained pair, and three boundary lanes. */
static void profile(batch *in, int i, int index)
{
    const int mode = index / LIMIT;
    const int p = 1 + index % LIMIT;
    in->arg[P][i] = p;
    in->arg[D][i] = 1 + (index * 29) % 128;
    in->arg[A][i] = 1 + (index * 39989) % 65536;
    in->arg[W][i] = 1 + (index * 20731) % 65536;
    in->arg[K][i] = 1 + (index * 1093) % 65536;
    in->arg[TT_CAP][i] = mode == 0 ? 0 : MAX_CAP;
    in->arg[IT_CAP][i] = mode == 1 ? 0 : MAX_CAP;
    if (mode == 3) {
        in->arg[A][i] = 256;
        in->arg[W][i] = in->arg[K][i] = 1;
        in->arg[TT_CAP][i] = (p + in->arg[D][i]) * 256;
        in->arg[IT_CAP][i] = (1 + in->arg[D][i]) * 256;
    } else if (mode == 8) {
        in->arg[P][i] = p == 1 ? 1 : LIMIT + 2 - p;
        in->arg[D][i] = 128;
        in->arg[A][i] = in->arg[W][i] = in->arg[K][i] = 65536;
        in->arg[TT_CAP][i] = INT64_C(1) << 31;
    } else if (mode >= 4) {
        int64_t v[METRICS];
        predict(in, i, 1 + (index * 17) % p, v);
        in->arg[TT_CAP][i] = v[TTFT] - (mode == 5) + (mode == 7);
        in->arg[IT_CAP][i] = v[WORST] - (mode == 6) + (mode == 7);
    }
}

static bool grid(void)
{
    counts stats = {0};
    enum { PROFILES = 8 * LIMIT + 3 };
    for (int j = 0; j < PROFILES; j += LANES) {
        batch in = {0};
        for (int i = 0; i < LANES && j + i < PROFILES; ++i)
            profile(&in, i, j + i);
        if (!check(&in, NULL, &stats))
            return false;
    }
    report("native grid", stats);
    return stats.impossible && stats.impossible < stats.profiles;
}

static bool probe(const char *data, bool expected)
{
    FILE *f = tmpfile();
    if (!f)
        return false;
    counts stats = {0};
    bool ok = fputs(data, f) >= 0 && fseek(f, 0, SEEK_SET) == 0
              && verify_file(f, &stats) == expected && !ferror(f);
    return fclose(f) == 0 && ok;
}

static bool mutations(void)
{
    const char first[] = "[3,1,2,2,1,10,6,1,3,3,12,4,0,1,0,0]\n";
    char sample[] = "[3,1,2,2,1,10,6,1,3,3,12,4,0,1,0,0]\n"
                    "[3,1,2,2,1,10,6,2,3,2,10,6,1,1,1,0]\n"
                    "[3,1,2,2,1,10,6,3,3,0,8,8,1,0,0,0]\n";
    if (!probe(sample, true) || !probe(first, false))
        return false;
    char *field = sample + sizeof first;
    for (int j = 0; j < WIDTH; ++j) {
        char *digit = field + strcspn(field, ",]") - 1;
        *digit ^= 1;
        if (!probe(sample, false))
            return false;
        *digit ^= 1;
        field = digit + 2;
    }
    const char *bad[] = {
        "", "[]\n", "[01,1,1,1,1,2,2,1,1,0,2,2,1,1,1,0]\n",
        "[1,1,1,1,1,2,2,1,1,0,2,2,1,1,1,0]",
        "[1,1,1,1,1,2,2,1,1,0,2,2,1,1,1,0]\n\n",
        "[1,1,1,1,1,2,2,1,1,0,2,2,1,1,1,1]\n",
        "[1,1,1,1,1,18446744073709551616,2,1,1,0,2,2,1,1,1,0]\n",
        "[1,0,1,1,1,2,2,1,1,0,1,1,1,1,1,0]\n",
        "[1,129,1,1,1,130,130,1,1,0,130,130,1,1,1,0]\n"
    };
    const size_t n = sizeof bad / sizeof *bad;
    for (size_t i = 0; i < n; ++i)
        if (!probe(bad[i], false))
            return false;

    batch in = {0};
    results ref = {0}, got = {0};
    profile(&in, 0, 3 * LIMIT + 7);
    scalar(&in, &ref);
    for (int k = 0; k < count; ++k) {
        engines[k].run(&in, &got);
        if (!matches(&in, &ref, &got, NULL) || !ticks_match(&in, &got, NULL))
            return false;
        for (int j = 0; j <= METRICS; ++j) {
            int64_t *x = j < METRICS ? &got.budget[3][j][0] : &got.impossible[0];
            *x ^= INT64_C(1) << 32;
            if (matches(&in, &ref, &got, NULL))
                return false;
            *x ^= INT64_C(1) << 32;
        }
        /* P=8, B=3 has chunks 3,3,2. Flip one tick, then swap the last two. */
        const int base = LIMIT + LIMIT / 2;
        got.tick[base][0] ^= 1;
        if (ticks_match(&in, &got, NULL))
            return false;
        got.tick[base][0] ^= 1;
        const int64_t t = got.tick[base + 1][0];
        got.tick[base + 1][0] = got.tick[base + 2][0];
        got.tick[base + 2][0] = t;
        if (ticks_match(&in, &got, NULL))
            return false;
    }
    const int faults = count * (METRICS + 3);
    printf("native mutations rejected=%zu (file=%zu output=%d)\n",
           WIDTH + 1 + n + faults, WIDTH + 1 + n, faults);
    return true;
}

static bool benchmark(void)
{
    enum { ROUNDS = 7, REPEAT = 2048 };
    batch in = {0};
    results ref = {0}, got = {0};
    for (int i = 0; i < LANES; ++i) {
        profile(&in, i, (4 + i % 4) * LIMIT + LIMIT - 1 - i);
        in.arg[P][i] = LIMIT;
    }
    scalar(&in, &ref);
    double elapsed[3][ROUNDS];
    for (int r = 0; r < ROUNDS; ++r) {
        for (int j = 0; j < count; ++j) {
            int k = (r + j) % count;
            kernel run = engines[k].run;
            run(&in, &got);
            clock_t start = clock();
            for (int n = 0; n < REPEAT; ++n)
                run(&in, &got);
            clock_t stop = clock();
            if (start == (clock_t)-1 || stop == (clock_t)-1 || stop <= start ||
                !matches(&in, &ref, &got, engines[k].name) ||
                !ticks_match(&in, &got, engines[k].name))
                return false;
            double duration = (double)(stop - start) / CLOCKS_PER_SEC;
            int pos = r;
            while (pos > 0 && elapsed[k][pos - 1] > duration) {
                elapsed[k][pos] = elapsed[k][pos - 1];
                --pos;
            }
            elapsed[k][pos] = duration;
        }
    }
    printf("median CPU time, %d rounds x %d batches, %d profiles x %d budgets\n",
           ROUNDS, REPEAT, LANES, LIMIT);
    for (int k = 0; k < count; ++k) {
        double t = elapsed[k][ROUNDS / 2];
        printf("%s %.3f ns/budget %.3fx\n", engines[k].name,
               t * 1e9 / (REPEAT * LANES * LIMIT), elapsed[0][ROUNDS / 2] / t);
    }
    return true;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fputs("usage: verify FILE.jsonl | --bench\n", stderr);
        return EXIT_FAILURE;
    }
    int slots = 0;
    for (int b = 1; b <= LIMIT; ++b)
        slots += (LIMIT + b - 1) / b;
    if (slots != TICKS) {
        fputs("invalid tick capacity\n", stderr);
        return EXIT_FAILURE;
    }
    dispatch();
    fputs("native engines", stdout);
    for (int k = 0; k < count; ++k)
        printf(" %s", engines[k].name);
    putchar('\n');
    if (!strcmp(argv[1], "--bench"))
        return benchmark() ? EXIT_SUCCESS : EXIT_FAILURE;
    FILE *input = fopen(argv[1], "rb");
    if (!input) {
        perror("open oracle");
        return EXIT_FAILURE;
    }
    counts stats = {0};
    bool ok = verify_file(input, &stats);
    if (fclose(input) || !ok) {
        fputs("invalid or inconsistent oracle\n", stderr);
        return EXIT_FAILURE;
    }
    report("native oracle", stats);
    if (!grid() || !mutations()) {
        fputs("native verification failed\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
