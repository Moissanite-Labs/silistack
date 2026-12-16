#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COUNT(array) (sizeof(array) / sizeof(*(array)))

static const Engine *engines[3];
static size_t n_engines;

static void fail(const char *why) {
    fprintf(stderr, "FAIL %s\n", why);
    exit(EXIT_FAILURE);
}

static Word *words(size_t count) {
    Word *a = calloc(count, sizeof(*a));
    if (!a) fail("allocation");
    return a;
}

static Maps maps(size_t count) {
    Word *a = words(2 * count);
    return (Maps){a, a + count};
}

static Plan plan_for(size_t n) {
    Plan plan;
    if (!plan_init(&plan, n)) fail("transform length or allocation");
    return plan;
}

/* Fixed test inputs include the field boundaries and ordinary residues. */
static void fill(Word *dst, size_t n, Word seed) {
    const Word edge[] = {0, 1, PRIME - 1, PRIME - 2, PRIME / 2};
    for (size_t i = 0; i < n; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        size_t slot = seed & 63;
        dst[i] = slot < COUNT(edge) ? edge[slot] : seed % PRIME;
    }
}

static bool same(const Word *a, const Word *b, size_t n) {
    return memcmp(a, b, n * sizeof(Word)) == 0;
}

static void compare(const Engine *e, const char *what, const Word *want,
                    const Word *got, size_t n) {
    if (same(want, got, n)) return;
    size_t i = 0;
    while (i < n && want[i] == got[i]) ++i;
    fprintf(stderr, "FAIL %s %s, word %zu/%zu, expected %" PRIu32 ", got %" PRIu32 "\n",
            e->name, what, i, n, want[i], got[i]);
    exit(EXIT_FAILURE);
}

/* Independent references use ordinary 64-bit arithmetic and remainder. */
static Word bin(const Word *x, size_t n, size_t k) {
    size_t exp = ((PRIME - 1) / n) * k;
    uint64_t step = 1;
    for (size_t bit = 1u << 29; bit; bit >>= 1) {
        step = step * step % PRIME;
        if (exp & bit) step = step * 3 % PRIME;
    }
    uint64_t sum = 0;
    for (size_t i = n; i > 0; --i) sum = (sum * step + x[i-1]) % PRIME;
    return (Word)sum;
}

static void transforms(size_t n) {
    Plan plan = plan_for(n);
    Word *x = words(n), *spectrum = words(n), *buf = words(n);
    fill(x, n, 61881u + (Word)n);
    for (size_t j = 0; j < n_engines; ++j) {
        const Engine *e = engines[j];
        memcpy(buf, x, n * sizeof(Word));
        e->ntt(&plan, buf, false);
        if (j == 0) {
            memcpy(spectrum, buf, n * sizeof(Word));
            for (size_t i = 0; i < n; ++i) {
                if (n <= 256 || i < 3 || i == n/2 || i == n-1) {
                    if (spectrum[i] != bin(x, n, i)) fail("direct frequency bin");
                }
            }
        } else {
            compare(e, "forward transform", spectrum, buf, n);
        }
        e->ntt(&plan, buf, true);
        compare(e, "inverse transform", x, buf, n);
    }
    free(buf);
    free(spectrum);
    free(x);
    plan_free(&plan);
}

static void direct(const Word *a, const Word *b, Word *out, size_t length) {
    /* Add the product into a zero-initialized buffer. */
    for (size_t i = 0; i < length; ++i) {
        for (size_t j = 0; j < length; ++j)
            out[i+j] = (out[i+j] + (uint64_t)a[i] * b[j]) % PRIME;
    }
}

static void convolution(const Word *a, const Word *b, const Word *expected, size_t len) {
    size_t total = 2 * len - 1, n = ceil_pow2(total);
    Plan plan = plan_for(n);
    Word *x = words(n), *y = words(n);
    for (size_t j = 0; j < n_engines; ++j) {
        for (size_t i = 0; i < n; ++i) {
            x[i] = i < len ? a[i] : 0;
            y[i] = i < len ? b[i] : 0;
        }
        convolve(engines[j], &plan, x, y);
        compare(engines[j], "convolution", expected, x, total);
        for (size_t i = total; i < n; ++i)
            if (x[i]) fail("nonzero padding");
    }
    free(x);
    free(y);
    plan_free(&plan);
}

static void serial(Maps in, Maps out, size_t len, size_t lanes) {
    for (size_t i = 0; i < len * lanes; ++i) {
        uint64_t a = i < lanes ? 1 : out.a[i-lanes];
        uint64_t b = i < lanes ? 0 : out.b[i-lanes];
        out.a[i] = a * in.a[i] % PRIME;
        out.b[i] = (b * in.a[i] + in.b[i]) % PRIME;
    }
}

static void scans(Maps in, Maps expected, size_t len, size_t lanes) {
    Maps out = maps(ceil_pow2(len) * lanes);
    for (size_t j = 0; j < n_engines; ++j) {
        const Engine *e = engines[j];
        e->scan(in, out, len, lanes);
        compare(e, "scan slopes", expected.a, out.a, len * lanes);
        compare(e, "scan offsets", expected.b, out.b, len * lanes);
    }
    free(out.a);
}

static size_t detected;

static void reject(const Word *expected, const Word *mutated, size_t n, const char *what) {
    if (same(expected, mutated, n)) fail(what);
    ++detected;
}

/* Structurally valid faults. Require detection by the same comparison used
   in the positive tests and verify the clean baseline on the same inputs. */
static void mutations(const Engine *e) {
    enum { N = 128, L = 64, B = 19 };
    Plan plan = plan_for(N);
    Word a[L], b[L], expected[N] = {0}, x[N], y[N];
    fill(a, L, 71);
    fill(b, L, 981);
    direct(a, b, expected, L);
    Word *targets[] = {plan.roots[0]+81, plan.roots[1]+85, &plan.scale, plan.reverse+1};
    for (size_t j = 0; j <= COUNT(targets); ++j) {
        if (j) *targets[j-1] ^= 1;
        for (size_t i = 0; i < N; ++i) {
            x[i] = i < L ? a[i] : 0;
            y[i] = i < L ? b[i] : 0;
        }
        convolve(e, &plan, x, y);
        if (j) {
            *targets[j-1] ^= 1;
            reject(expected, x, N, "undetected plan fault");
        } else {
            compare(e, "control", expected, x, N);
            x[L+1] ^= 1;
            reject(expected, x, N, "undetected tail bit");
        }
    }
    plan_free(&plan);
    plan = plan_for(L);
    memcpy(x, a, sizeof(a));
    memcpy(y, b, sizeof(b));
    convolve(e, &plan, x, y);
    reject(expected, x, L, "undetected circular alias");
    for (size_t i = 0; i < L; ++i)
        if (x[i] != (expected[i] + expected[L+i]) % PRIME) fail("alias residual");
    plan_free(&plan);

    Maps in = maps(L*B), out = maps(L*B), want = maps(L*B);
    fill(in.a, L*B, 412);
    fill(in.b, L*B, 589);
    serial(in, want, L, B);
    e->scan(in, out, L, B);
    compare(e, "control slopes", want.a, out.a, L*B);
    compare(e, "control offsets", want.b, out.b, L*B);
    out.a[8*B+6] ^= 1;
    reject(want.a, out.a, L*B, "undetected slope bit");
    out.b[L*B-1] ^= 1;
    reject(want.b, out.b, L*B, "undetected final offset bit");
    in.b[3*B+8] ^= 1;
    e->scan(in, out, L, B);
    reject(want.b, out.b, L*B, "undetected input bit");
    in.b[3*B+8] ^= 1;
    for (size_t k = 0; k < B; ++k) {
        Word t = in.a[k];
        in.a[k] = in.a[k+B];
        in.a[k+B] = t;
        t = in.b[k];
        in.b[k] = in.b[k+B];
        in.b[k+B] = t;
    }
    e->scan(in, out, L, B);
    reject(want.b + B, out.b + B, B, "undetected composition order");
    free(in.a);
    free(out.a);
    free(want.a);
}

static void verify(void) {
    const size_t lengths[] = {1,2,3,4,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,
                              255,256,257,511,512,513,1023,1024,1025};
    const size_t batches[] = {1,2,3,4,7,8,9,15,16,17,23,31,32,33,48,63,64,65};
    Plan plan;
    if (plan_init(&plan, 0) || plan_init(&plan, 3) || plan_init(&plan, 2*MAX_NTT))
        fail("invalid NTT size accepted");
    for (size_t logn = 0; logn <= 16; ++logn) transforms(1u << logn);
    for (size_t i = 0; i < COUNT(lengths); ++i) {
        size_t len = lengths[i];
        Word *a = words(len), *b = words(len), *out = words(2*len-1);
        fill(a, len, 701 + (Word)len);
        fill(b, len, 1039 + (Word)len);
        direct(a, b, out, len);
        convolution(a, b, out, len);
        free(a);
        free(b);
        free(out);
        for (size_t j = 0; j < COUNT(batches); ++j) {
            size_t lanes = batches[j];
            Maps in = maps(len * lanes), want = maps(len * lanes);
            fill(in.a, len*lanes, 2347 + (Word)j);
            fill(in.b, len*lanes, 7117 + (Word)i);
            serial(in, want, len, lanes);
            scans(in, want, len, lanes);
            free(in.a);
            free(want.a);
        }
    }
    for (size_t j = 0; j < n_engines; ++j) mutations(engines[j]);
    if (detected != 10 * n_engines) fail("incomplete fault coverage");
    printf("PASS native");
    for (size_t j = 0; j < n_engines; ++j) printf(" %s", engines[j]->name);
    printf(" | 17 NTT sizes, %zu convolutions, %zu scan shapes per path, "
           "%zu faults detected, zero differing bits\n",
           COUNT(lengths), COUNT(lengths) * COUNT(batches), detected);
}

/* Bounded token parsing avoids narrowing overflow in formatted input. */
static int skip_spaces(void) {
    int c;
    do c = getchar(); while (isspace(c));
    return c;
}

static Word number(Word limit) {
    int c = skip_spaces();
    if (!isdigit(c)) fail("expected decimal number");
    uint64_t value = 0;
    do {
        value = 10 * value + (unsigned)(c - '0');
        if (value > limit) fail("number out of range");
        c = getchar();
    } while (isdigit(c));
    if (c != EOF && !isspace(c)) fail("expected whitespace");
    return (Word)value;
}

static void vectors(void) {
    size_t conv_count = 0, scan_count = 0;
    for (;;) {
        int kind = skip_spaces();
        if (kind == EOF) break;
        if ((kind != 'C' && kind != 'S') || !isspace(getchar())) fail("vector kind");
        size_t len = number(1u << 20);
        if (!len) fail("empty vector");
        if (kind == 'C') {
            Word *a = words(len), *b = words(len), *want = words(2*len-1);
            for (size_t i = 0; i < len; ++i) a[i] = number(PRIME - 1);
            for (size_t i = 0; i < len; ++i) b[i] = number(PRIME - 1);
            for (size_t i = 0; i < 2*len-1; ++i) want[i] = number(PRIME - 1);
            convolution(a, b, want, len);
            free(a);
            free(b);
            free(want);
            ++conv_count;
        } else {
            /* Replicate with scaled offsets to exercise vector and tail lanes. */
            size_t lanes = len <= 32768 ? 17 : 1;
            Maps in = maps(len * lanes), want = maps(len * lanes);
            for (size_t i = 0; i < len; ++i) {
                Word a = number(PRIME - 1);
                for (size_t j = 0; j < lanes; ++j) in.a[i*lanes+j] = a;
            }
            for (size_t i = 0; i < len; ++i) {
                Word b = number(PRIME - 1);
                for (size_t j = 0; j < lanes; ++j)
                    in.b[i*lanes+j] = (uint64_t)b * (j+1) % PRIME;
            }
            serial(in, want, len, lanes);
            for (size_t i = 0; i < len; ++i)
                if (want.b[i*lanes] != number(PRIME - 1)) fail("reference prefix");
            scans(in, want, len, lanes);
            free(in.a);
            free(want.a);
            ++scan_count;
        }
    }
    if (ferror(stdin) || !(conv_count + scan_count)) fail("missing vectors or read error");
    printf("PASS native vectors | %zu convolutions, %zu scans, %zu paths\n",
           conv_count, scan_count, n_engines);
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) fail("clock");
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

enum { ROUNDS = 7, REPS = 8 };

static double median(double samples[ROUNDS]) {
    for (size_t i = 1; i < ROUNDS; ++i) {
        double value = samples[i];
        size_t j = i;
        while (j && samples[j-1] > value) {
            samples[j] = samples[j-1];
            --j;
        }
        samples[j] = value;
    }
    return samples[ROUNDS/2];
}

static void benchmark(void) {
    enum { LEN = 16384, N = 2*LEN, T = 2048, B = 64 };
    Plan plan = plan_for(N);
    Maps in = maps(T*B), out = maps(T*B), expected = maps(T*B);
    Word *x = words(N), *y = words(N), *ref = words(N);
    fill(in.a, T*B, 5281);
    fill(in.b, T*B, 9091);
    serial(in, expected, T, B);
    memcpy(ref, in.a, LEN * sizeof(Word));
    memcpy(y, in.b, LEN * sizeof(Word));
    convolve(engines[0], &plan, ref, y);
    double conv[3][ROUNDS], scan[3][ROUNDS];

    /* One warm-up round. Rotate the first engine and verify each sample. */
    for (size_t round = 0; round <= ROUNDS; ++round) {
        for (size_t k = 0; k < n_engines; ++k) {
            size_t j = (round + k) % n_engines;
            const Engine *e = engines[j];
            double t = now();
            for (int i = 0; i < REPS; ++i) {
                memcpy(x, in.a, LEN * sizeof(Word));
                memcpy(y, in.b, LEN * sizeof(Word));
                memset(x + LEN, 0, LEN * sizeof(Word));
                memset(y + LEN, 0, LEN * sizeof(Word));
                convolve(e, &plan, x, y);
            }
            double elapsed = now() - t;
            if (round) conv[j][round-1] = elapsed * 1e6 / REPS;
            compare(e, "timed convolution", ref, x, N);
            t = now();
            for (int i = 0; i < REPS; ++i) e->scan(in, out, T, B);
            elapsed = now() - t;
            if (round) scan[j][round-1] = elapsed * 1e6 / REPS;
            compare(e, "timed slopes", expected.a, out.a, T*B);
            compare(e, "timed offsets", expected.b, out.b, T*B);
        }
    }

    printf("Median of %d rounds x %d calls, convolution L=%d, scan T=%d B=%d\n",
           ROUNDS, REPS, LEN, T, B);
    double c0 = median(conv[0]), s0 = median(scan[0]);
    for (size_t i = 0; i < n_engines; ++i) {
        double c = median(conv[i]), s = median(scan[i]);
        printf("%-8s convolution %.2f us %.3fx | scan %.2f us %.3fx\n",
               engines[i]->name, c, c0/c, s, s0/s);
    }
    free(in.a);
    free(out.a);
    free(expected.a);
    free(x);
    free(y);
    free(ref);
    plan_free(&plan);
}

int main(int argc, char **argv) {
    n_engines = available(engines);
    if (argc == 1) verify();
    else if (argc == 2 && strcmp(argv[1], "--vectors") == 0) vectors();
    else if (argc == 2 && strcmp(argv[1], "--bench") == 0) benchmark();
    else fail("usage: verifier [--vectors | --bench]");
    return EXIT_SUCCESS;
}
