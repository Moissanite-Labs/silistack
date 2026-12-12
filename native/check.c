#define _POSIX_C_SOURCE 200809L

#include "engine.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Independent reference: walk the grid, doubling the step when the
   significand rolls over. Include one virtual value for the overflow tie. */
typedef struct {
    fp8_format fmt;
    int last;
    int64_t grid[128];
} book;

static book make_book(fp8_format fmt)
{
    book b = {fmt, fmt == E4M3FN ? 126 : 123, {0}};
    int64_t step = 1;
    for (int i = 1; i <= b.last + 1; ++i) {
        b.grid[i] = b.grid[i - 1] + step;
        if (b.grid[i] == step * (fmt == E4M3FN ? 16 : 8))
            step *= 2;
    }
    return b;
}

static int64_t value(const book *b, uint8_t c)
{
    int i = c & 127;
    if (i <= b->last)
        return c < 128 ? b->grid[i] : -b->grid[i];
    if (c == 124 || c == 252)
        return c == 124 ? FP8_POS_INF : FP8_NEG_INF;
    return FP8_NAN;
}

/* Linear scan over cell boundaries. One half of a minimum subnormal
   corresponds to 1 tick in encoder tests or 256 ticks on the E4 product grid. */
static uint8_t nearest(const book *b, int64_t x, uint8_t zero, bool sat, unsigned ticks)
{
    uint64_t mag = x < 0 ? 0 - (uint64_t)x : (uint64_t)x;
    int sign = x == 0 ? zero & 128 : (x < 0 ? 128 : 0);
    for (int i = 0; i <= b->last; ++i) {
        uint64_t mid = (uint64_t)(b->grid[i] + b->grid[i + 1]) * ticks;
        if (mag < mid || (mag == mid && !(i & 1)))
            return (uint8_t)(sign | i);
    }
    return (uint8_t)(sign | (b->last + !sat));
}

typedef enum {
    CLEAN, SUBNORMAL, REVERSE_SIGN, SPECIAL, ZERO_SIGN, ODD_TIE, CLAMP,
    LOW_PRODUCT_BIT, NARROW_SUM, ACCEPT_NAN, PARTIAL_WRITE, SWAMP, END_FAULTS
} fault;

/* Mutate observations before passing them through exactly the same comparisons.
   Each backend must first pass the complete unmodified run. */
static bool same(fault f, const char *test, size_t i, int64_t actual, int64_t expected)
{
    if (actual == expected)
        return true;
    if (f == CLEAN)
        fprintf(stderr, "%s[%zu] got %" PRId64 ", expected %" PRId64 "\n",
                test, i, actual, expected);
    return false;
}

static bool codecs(const fp8_engine *e, const book *b, fault f)
{
    /* Offset each buffer and cover all remainders modulo 8, 16 and 32. */
    uint8_t bytes[257];
    int64_t words[258];
    uint8_t *codes = bytes + 1;
    int64_t *decoded = words + 1;
    for (int i = 0; i < 256; ++i)
        codes[i] = (uint8_t)i;
    for (size_t pass = 0; pass <= 33; ++pass) {
        size_t n = pass == 33 ? 256 : pass;
        for (size_t i = 0; i < n; ++i)
            decoded[i] = value(b, codes[i]) ^ 1;
        words[0] = decoded[n] = 13;
        e->decode(b->fmt, codes, decoded, n);
        if (n == 256) {
            if (f == SUBNORMAL) decoded[1] = 0;
            if (f == REVERSE_SIGN) decoded[129] = decoded[1];
            if (f == SPECIAL) decoded[127] = FP8_POS_INF;
        }
        if (!same(f, "decode guard", 0, words[0], 13) ||
            !same(f, "decode guard", n, decoded[n], 13))
            return false;
        for (size_t i = 0; i < n; ++i)
            if (!same(f, "decode", i, decoded[i], value(b, codes[i])))
                return false;
    }

    /* Finite round trips, every transition (including overflow), both
       adjacent half-grid points, both signs and extreme int64 inputs. */
    int64_t storage[1025];
    uint8_t hints[1025], result[1026];
    int64_t *x = storage + 1;
    uint8_t *hint = hints + 1, *out = result + 1;
    size_t count = 0;
    for (int i = 0; i <= b->last; ++i) {
        for (int s = 0; s <= 128; s += 128) {
            int c = s | i;
            hint[count] = (uint8_t)c;
            x[count++] = 2 * decoded[c];
            int64_t mid = b->grid[i] + b->grid[i + 1];
            for (int d = -1; d <= 1; ++d) {
                hint[count] = (uint8_t)(128 - s);
                x[count++] = s ? -(mid + d) : mid + d;
            }
        }
    }
    const int64_t extremes[] = {
        INT64_MIN, INT64_MIN + 1, INT64_MAX, 0, INT64_C(1) << 33,
        463 * 1024, 464 * 1024, 465 * 1024
    };
    for (size_t i = 0; i < sizeof extremes / sizeof extremes[0]; ++i) {
        hint[count] = 255;
        x[count++] = extremes[i];
    }
    for (int mode = 0; mode < 4; ++mode) {
        bool sat = (mode & 1) != 0;
        const uint8_t *sign = mode & 2 ? NULL : hint;
        uint8_t want[1024];
        for (size_t i = 0; i < count; ++i)
            want[i] = nearest(b, x[i], sign ? sign[i] : 0, sat, 1);
        for (size_t pass = 0; pass <= 33; ++pass) {
            size_t n = pass == 33 ? count : pass;
            for (size_t i = 0; i < n; ++i)
                out[i] = want[i] ^ 1;
            result[0] = out[n] = 23;
            e->encode(b->fmt, x, sign, sat, out, n);
            if (n == count && mode == 0) {
                if (f == ZERO_SIGN) out[4] = 0;
                if (f == ODD_TIE) out[10] = 1;
            }
            if (n == count && mode == 1 && f == CLAMP)
                out[8 * b->last + 3] = (uint8_t)(b->last + 1);
            if (!same(f, "encode guard", 0, result[0], 23) ||
                !same(f, "encode guard", n, out[n], 23))
                return false;
            for (size_t i = 0; i < n; ++i)
                if (!same(f, "encode", i, out[i], want[i]))
                    return false;
        }
    }
    return true;
}

static bool one_dot(const fp8_engine *e, const uint8_t *a, const uint8_t *b,
                    size_t n, bool valid, int64_t sum, fault f)
{
    int64_t out = -31;
    bool ok = e->dot(a, b, n, &out);
    if (f == LOW_PRODUCT_BIT) out ^= 1;
    if (f == NARROW_SUM && ok) out &= UINT32_MAX;
    if (f == ACCEPT_NAN) ok = true;
    if (f == PARTIAL_WRITE && !ok) out = 0;
    return same(f, "dot status", n, ok, valid) &&
           same(f, "dot grid", n, out, valid ? sum : -31);
}

/* Evaluate every ordered byte pair both as a single term and repeated
   across a full vector. Invalid pairs must fail without writing a sum. */
static bool pairs(const fp8_engine *e, const book *b)
{
    uint8_t left[32], right[32];
    for (int i = 0; i < 256; ++i) {
        memset(left, i, sizeof left);
        for (int j = 0; j < 256; ++j) {
            memset(right, j, sizeof right);
            int64_t u = value(b, left[0]), v = value(b, right[0]);
            bool valid = u != FP8_NAN && v != FP8_NAN;
            int64_t p = valid ? u * v : 0;
            uint8_t rounded = valid ? nearest(b, p, 0, true, 256) : 127;
            if (!one_dot(e, left, right, 1, valid, p, CLEAN) ||
                !one_dot(e, left, right, 32, valid, 32 * p, CLEAN) ||
                !same(CLEAN, "sequential", 256 * i + j,
                      fp8_sequential(left, right, 1), rounded)) {
                fprintf(stderr, "failed operands %d, %d\n", i, j);
                return false;
            }
        }
    }
    return true;
}

static uint32_t next_word(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

static uint8_t finite_code(uint32_t *state)
{
    uint8_t x = (uint8_t)next_word(state);
    return (x & 127) == 127 ? x - 1 : x;
}

static bool batches(const fp8_engine *e, const book *b, fault f)
{
    uint8_t left[4097], right[4097];
    uint8_t *a = left + 1, *v = right + 1;
    const int64_t square = INT64_C(229376) * 229376;
    memset(a, 126, 4096);
    memset(v, 126, 4096);
    if (!one_dot(e, a, v, 4096, true, 4096 * square, f) ||
        !one_dot(e, a, v, FP8_DOT_LIMIT + 1, false, 0, CLEAN))
        return false;
    memset(v + 2048, 254, 2048);
    if (!one_dot(e, a, v, 4096, true, 0, CLEAN))
        return false;
    /* Leave a one-tick residual after cancellation of large terms. */
    a[2047] = v[2047] = 1;
    a[2048] = 0;
    if (!one_dot(e, a, v, 4096, true, 1, CLEAN))
        return false;
    for (size_t i = 0; i < 65; ++i) {
        a[i] = 127;
        if (!one_dot(e, a, v, 65, false, 0, f))
            return false;
        a[i] = 126;
        v[i] = 255;
        if (!one_dot(e, a, v, 65, false, 0, f))
            return false;
        v[i] = 126;
    }
    /* Tiny negative product, another negative zero, then exact cancellation. */
    const uint8_t l[] = {0x81, 0x80, 0x38, 0xb8};
    const uint8_t r[] = {0x01, 0x38, 0x38, 0x38};
    const uint8_t result[] = {0x80, 0x80, 0x38, 0x00};
    for (size_t i = 0; i < sizeof result; ++i)
        if (!same(CLEAN, "signed zero", i, fp8_sequential(l, r, i + 1), result[i]))
            return false;
    uint32_t state = 1234567;
    int64_t sum = 0;
    uint8_t seq = 0;
    for (size_t n = 0; n <= 4096; ++n) {
        if (n <= 128 || n >= 4064) {
            if (!one_dot(e, a, v, n, true, sum, CLEAN) ||
                !same(CLEAN, "sequential prefix", n, fp8_sequential(a, v, n), seq))
                return false;
        }
        if (n == 4096)
            break;
        a[n] = finite_code(&state);
        v[n] = finite_code(&state);
        int64_t product = value(b, a[n]) * value(b, v[n]);
        sum += product;
        int64_t exact = value(b, seq) * 512 + product;
        uint8_t zero = (seq == 128 && product == 0) ? a[n] ^ v[n] : 0;
        seq = nearest(b, exact, zero, true, 256);
    }
    memset(a, 0x20, 256); /* 1/8 */
    memset(v, 0x38, 256); /* 1 */
    for (size_t n = 1; n <= 256; ++n) {
        uint8_t observed = fp8_sequential(a, v, n);
        if (f == SWAMP && n == 256) observed = 0x58;
        int64_t expected = (int64_t)(n < 16 ? n : 16) * 64;
        if (!one_dot(e, a, v, n, true, (int64_t)n * 32768, CLEAN) ||
            !same(f, "sequential eighths", n, value(b, observed), expected))
            return false;
    }
    return true;
}

static bool verify(const fp8_engine *e, const book *four, const book *five)
{
    if (!codecs(e, four, CLEAN) || !codecs(e, five, CLEAN) ||
        !pairs(e, four) || !batches(e, four, CLEAN))
        return false;
    for (fault f = CLEAN + 1; f < END_FAULTS; ++f) {
        bool missed = f <= CLAMP ? codecs(e, four, f) || codecs(e, five, f)
                                 : batches(e, four, f);
        if (missed) {
            fprintf(stderr, "undetected mutation %d\n", f);
            return false;
        }
    }
    return true;
}

static void dump(const fp8_engine *e, const book *b)
{
    uint8_t code[256], back[256], tie[256];
    int64_t y[256], x[256] = {0}, m[256] = {0};
    for (int i = 0; i < 256; ++i)
        code[i] = (uint8_t)i;
    e->decode(b->fmt, code, y, 256);
    for (int i = 0; i < 256; ++i) {
        if ((i & 127) <= b->last) x[i] = 2 * y[i];
        if ((i & 127) < b->last) m[i] = y[i] + y[i + 1];
    }
    e->encode(b->fmt, x, code, false, back, 256);
    e->encode(b->fmt, m, NULL, false, tie, 256);
    for (int i = 0; i < 256; ++i) {
        printf("%s\t%d\t", b->fmt == E4M3FN ? "E4M3FN" : "E5M2", i);
        if ((i & 127) > b->last) {
            const char *tag = y[i] == FP8_NAN ? "NaN" : (y[i] < 0 ? "-inf" : "+inf");
            printf("%s\t-\t-\n", tag);
        } else {
            printf("%" PRId64 "\t%d\t", y[i], back[i]);
            if ((i & 127) < b->last) printf("%d\n", tie[i]);
            else puts("-");
        }
    }
}

/* Pair i with (i + shift) mod 256. Filter NaN pairs before calling dot.
   Compare all supported implementations with the same exact reference. */
static bool rotations(const book *b, bool tabulate)
{
    uint8_t a[256], v[256];
    for (int shift = 0; shift < 256; ++shift) {
        size_t n = 0;
        int64_t total = 0;
        for (int i = 0; i < 256; ++i) {
            uint8_t j = (uint8_t)(i + shift);
            int64_t x = value(b, (uint8_t)i), y = value(b, j);
            if (x == FP8_NAN || y == FP8_NAN)
                continue;
            a[n] = (uint8_t)i;
            v[n++] = j;
            total += x * y;
        }
        int64_t observed = 0;
        for (int id = SCALAR; id < ENGINE_COUNT; ++id) {
            const fp8_engine *e = fp8_get(id);
            if (e && (!e->dot(a, v, n, &observed) ||
                      !same(CLEAN, "rotation", (size_t)shift, observed, total)))
                return false;
        }
        if (tabulate)
            printf("dot\t%d\t%zu\t%" PRId64 "\n", shift, n, observed);
    }
    return true;
}

enum { TERMS = 16384, TRIALS = 7 };
typedef enum { DECODE, ENCODE, DOT } operation;

typedef struct {
    uint8_t a[TERMS], b[TERMS], enc[TERMS];
    int64_t x[TERMS], dec[TERMS];
} workload;

static volatile uint64_t sink;

static uint64_t now_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}

static uint64_t run(const fp8_engine *e, fp8_format fmt, operation op,
                    workload *w, size_t reps)
{
    uint64_t start = now_ns();
    for (size_t i = 0; i < reps; ++i) {
        size_t index = i % TERMS;
        if (op == DECODE) {
            e->decode(fmt, w->a, w->dec, TERMS);
            sink ^= (uint64_t)w->dec[index];
        } else if (op == ENCODE) {
            e->encode(fmt, w->x, w->a, false, w->enc, TERMS);
            sink ^= w->enc[index];
        } else {
            int64_t result;
            if (!e->dot(w->a, w->b, TERMS, &result))
                exit(EXIT_FAILURE);
            sink ^= (uint64_t)result;
        }
    }
    return now_ns() - start;
}

static void benchmark(const book *b, operation op)
{
    workload w;
    uint32_t state = 42;
    for (size_t i = 0; i < TERMS; ++i) {
        w.a[i] = op == DOT ? finite_code(&state) : (uint8_t)next_word(&state);
        w.b[i] = finite_code(&state);
        unsigned j = next_word(&state) % (b->last + 1);
        /* Alternate representable values with transition midpoints. */
        w.x[i] = b->grid[j] + b->grid[j + (i & 1)];
        if (w.a[i] & 128) w.x[i] = -w.x[i];
    }
    double scalar = 0;
    const char *names[] = {"decode", "encode", "dot"};
    for (int id = SCALAR; id < ENGINE_COUNT; ++id) {
        const fp8_engine *e = fp8_get(id);
        if (!e) continue;
        size_t reps = 1;
        while (run(e, b->fmt, op, &w, reps) < 4000000)
            reps *= 2;
        uint64_t samples[TRIALS];
        for (int i = 0; i < TRIALS; ++i) {
            uint64_t t = run(e, b->fmt, op, &w, reps);
            int j = i;
            while (j > 0 && samples[j - 1] > t) {
                samples[j] = samples[j - 1];
                --j;
            }
            samples[j] = t;
        }
        uint64_t median = samples[TRIALS / 2];
        double ns = (double)median / reps / TERMS;
        if (id == SCALAR) scalar = ns;
        printf("%s %-6s %-8s reps=%zu median_ns=%" PRIu64
               " ns/term=%.4f speedup=%.2fx\n",
               b->fmt == E4M3FN ? "E4M3FN" : "E5M2  ", names[op], e->name,
               reps, median, ns, scalar / ns);
    }
}

int main(int argc, char **argv)
{
    bool tabulate = argc == 2 && strcmp(argv[1], "--dump") == 0;
    bool bench = argc == 2 && strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !tabulate && !bench) {
        fprintf(stderr, "usage: %s [--bench|--dump]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const book four = make_book(E4M3FN), five = make_book(E5M2);
    if (four.grid[126] != 448 * 512 || five.grid[123] != INT64_C(57344) * 65536 ||
        FP8_DOT_LIMIT != INT64_MAX / (four.grid[126] * four.grid[126]))
        return EXIT_FAILURE;
    const fp8_engine *best = NULL;
    for (int id = SCALAR; id < ENGINE_COUNT; ++id) {
        const fp8_engine *e = fp8_get(id);
        if (!e) {
            if (id == SCALAR) return EXIT_FAILURE;
            if (!tabulate) printf("skip %s (unavailable)\n", id == AVX2 ? "AVX2" : "AVX-512F");
            continue;
        }
        if (!verify(e, &four, &five)) {
            fprintf(stderr, "native verification failed for %s\n", e->name);
            return EXIT_FAILURE;
        }
        best = e;
        if (!tabulate)
            printf("PASS %-8s codes=512 finite=502 signed_ties=498 pairs=65536 "
                   "mismatches=0 mutations_rejected=%d\n", e->name, END_FAULTS - 1 + CLAMP);
    }
    if (!best || fp8_best() != best)
        return EXIT_FAILURE;
    if (tabulate) {
        dump(best, &four);
        dump(best, &five);
    } else {
        printf("dispatch=%s swamping=2 exact=32\n", best->name);
    }
    if (!rotations(&four, tabulate))
        return EXIT_FAILURE;
    if (bench) {
        printf("benchmark terms=%d trials=%d\n", TERMS, TRIALS);
        benchmark(&four, DECODE);
        benchmark(&five, DECODE);
        benchmark(&four, ENCODE);
        benchmark(&five, ENCODE);
        benchmark(&four, DOT);
    }
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
