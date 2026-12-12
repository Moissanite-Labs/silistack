#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
#define SIMD 1
#include <immintrin.h>
#endif

enum { ROWS = 4099, POLAR = 256, TILE = 128, TILES = (ROWS + TILE - 1) / TILE };
enum { IN = 12, CUBIC = 4, QUINTIC = 10, STEEP = 16, DEFECT = 22, TRACE, FROB, OUT };
typedef struct { _Alignas(64) int64_t field[IN][TILE]; } inputs;
typedef struct { _Alignas(64) int64_t field[OUT][TILE]; } outputs;
typedef void (*kernel)(const inputs *, outputs *, size_t, size_t);
typedef struct { const char *name; kernel run; } engine;

static inputs batch[TILES];
static outputs expected[TILES], observed[TILES];

#define ATTR
#define KERNEL scalar
#define WORD int64_t
#define LANES 1
#define K(x) ((int64_t)(x))
#define LOAD(p) (*(p))
#define STORE(p, x) (*(p) = (x))
#define MUL(a, b) ((a) * (b))
#define ADD(a, b) ((a) + (b))
#define SUB(a, b) ((a) - (b))
#include "kernel.inc"

#ifdef SIMD
#define ATTR __attribute__((target("avx2")))
#define KERNEL avx2
#define WORD __m256i
#define LANES 4
#define K(x) _mm256_set1_epi64x(x)
#define LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define STORE(p, x) _mm256_storeu_si256((__m256i *)(p), (x))
#define MUL _mm256_mul_epi32
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#include "kernel.inc"

#define ATTR __attribute__((target("avx512f")))
#define KERNEL avx512f
#define WORD __m512i
#define LANES 8
#define K(x) _mm512_set1_epi64(x)
#define LOAD(p) _mm512_loadu_si512(p)
#define STORE(p, x) _mm512_storeu_si512((p), (x))
#define MUL _mm512_mul_epi32
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#include "kernel.inc"
#endif

static size_t dispatch(engine list[3])
{
    size_t count = 0;
    list[count++] = (engine){"scalar", scalar};
#ifdef SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        list[count++] = (engine){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        list[count++] = (engine){"avx512f", avx512f};
#endif
    return count;
}

/* Independent reference on ordinary row-major records. Form the 3-by-3
 * right Gram H, then GH and (GH)H. Compute defect from the trace expansion
 * tr((O' O)^2) - 2*25*tr(O' O) + 2*625. Inputs are checked before use. */
static void reference(const int64_t *g, int64_t *out)
{
    const int64_t *o = g + 6;
    int64_t h[3][3] = {0}, gh[6] = {0};
    memset(out, 0, OUT * sizeof(*out));
    out[DEFECT] = 1250;
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            h[i][j] = g[i] * g[j] + g[i + 3] * g[j + 3];
            int64_t e = o[i] * o[j] + o[i + 3] * o[j + 3];
            out[DEFECT] += e * e;
            if (i == j) {
                out[DEFECT] -= 50 * e;
                out[FROB] += h[i][j];
            }
        }
    }
    for (size_t t = 0; t < 6; ++t) {
        out[TRACE] += g[t] * o[t];
        for (size_t i = 0; i < 2; ++i)
            out[2 * (t / 3) + i] += g[t] * g[3 * i + t % 3];
        for (size_t j = 0; j < 3; ++j)
            gh[t] += g[3 * (t / 3) + j] * h[j][t % 3];
    }
    for (size_t t = 0; t < 6; ++t) {
        int64_t ghh = 0;
        for (size_t j = 0; j < 3; ++j)
            ghh += gh[3 * (t / 3) + j] * h[j][t % 3];
        out[CUBIC + t] = 75 * g[t] - gh[t];
        out[QUINTIC + t] = 9375 * g[t] - 250 * gh[t] + 3 * ghh;
        out[STEEP + t] = 21528125 * g[t] - 1193750 * gh[t] + 20315 * ghh;
    }
}

static void fail(const char *reason)
{
    fprintf(stderr, "native verification failed: %s\n", reason);
    exit(EXIT_FAILURE);
}

/* Here g and o are integer numerators. H = g o' has denominator 25.
 * If o o' = 25 I, H o = 25 g, and H is symmetric positive semidefinite,
 * H^2 = 25 g g'. Its eigenvalues are the scaled singular values, even
 * at rank loss. Check both the determinant and the squared trace. */
static bool polar(const int64_t *g, const int64_t *ref)
{
    const int64_t *o = g + 6;
    int64_t h[2][2] = {0};
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 2; ++j)
            for (size_t k = 0; k < 3; ++k)
                h[i][j] += g[3 * i + k] * o[3 * j + k];
    int64_t det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
    if (ref[DEFECT] || h[0][1] != h[1][0] || h[0][0] < 0 || h[1][1] < 0 || det < 0)
        return false;
    for (size_t t = 0; t < 6; ++t) {
        if (h[t / 3][0] * o[t % 3] + h[t / 3][1] * o[3 + t % 3] != 25 * g[t])
            return false;
    }
    return ref[TRACE] == h[0][0] + h[1][1] &&
           det * det == 625 * (ref[0] * ref[3] - ref[1] * ref[2]) &&
           ref[TRACE] * ref[TRACE] == 25 * ref[FROB] + 2 * det;
}

static size_t test_polar(void)
{
    for (size_t i = 0; i <= 9; ++i) {
        int64_t row[IN] = {1, 0, 0, 0, 1, 0, 5, 0, 0, 0, 5, 0}, ref[OUT];
        switch (i) {
        case 1: row[6] = 4; break;           /* non-isometry */
        case 2: row[1] = 1; break;           /* asymmetry */
        case 3: row[0] = -1; break;
        case 4: row[4] = -1; break;
        case 5: row[1] = row[3] = 2; break;  /* indefinite */
        case 6: row[2] = 1; break;           /* outside row span */
        }
        reference(row, ref);
        if (i == 7) ++ref[TRACE];
        if (i == 8) ++ref[0];
        if (i == 9) ++ref[FROB];
        if (polar(row, ref) != (i == 0))
            fail("polar mutation");
    }
    return 9;
}

/* Canonical JSONL subset: a flat, compact, newline-terminated array of
 * decimal integers. No whitespace, extensions, negative zero or coercions. */
static bool parse(const char *p, int64_t fields[IN + OUT])
{
    if (*p++ != '[')
        return false;
    for (size_t i = 0; i < IN + OUT; ++i) {
        const char *digits = p + (*p == '-');
        if (*digits < '0' || *digits > '9' || (*digits == '0' && digits != p))
            return false;
        char *end;
        errno = 0;
        intmax_t v = strtoimax(p, &end, 10);
        if (errno || v < INT64_MIN || v > INT64_MAX ||
            (*digits == '0' && end != digits + 1) ||
            (i < IN && (v < -5 || v > 5)) ||
            *end != (i + 1 == IN + OUT ? ']' : ','))
            return false;
        fields[i] = (int64_t)v;
        p = end + 1;
    }
    return p[0] == '\n' && p[1] == '\0';
}

static size_t test_parser(void)
{
    char line[256];
    int64_t fields[IN + OUT];
    const char *bad[] = {"6", "-6", " 0", "00", "1e0", "-0", "+1", "",
                         "9223372036854775808", "0,0", "null"};
    for (size_t i = 0; i < 1 + sizeof(bad) / sizeof(*bad); ++i) {
        size_t offset = (size_t)snprintf(line, sizeof(line), "[%s", i ? bad[i - 1] : "0");
        for (size_t j = 1; j < IN + OUT; ++j) {
            line[offset++] = ',';
            line[offset++] = '0';
        }
        memcpy(line + offset, "]\n", 3);
        if (parse(line, fields) != (i == 0))
            fail("parser mutation");
    }
    return sizeof(bad) / sizeof(*bad);
}

static void load_records(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        fail("cannot open fixture file");
    for (size_t row = 0; row < ROWS; ++row) {
        char line[1024];
        int64_t fields[IN + OUT], ref[OUT];
        if (!fgets(line, sizeof(line), f) || !parse(line, fields)) {
            fprintf(stderr, "bad or missing record %zu\n", row + 1);
            exit(EXIT_FAILURE);
        }
        reference(fields, ref);
        if (row < POLAR && !polar(fields, ref)) {
            fprintf(stderr, "polar certificate failed at record %zu\n", row + 1);
            exit(EXIT_FAILURE);
        }
        size_t tile = row / TILE, k = row % TILE;
        for (size_t j = 0; j < IN; ++j)
            batch[tile].field[j][k] = fields[j];
        for (size_t j = 0; j < OUT; ++j) {
            if (ref[j] != fields[j + IN]) {
                fprintf(stderr, "record %zu field %zu: expected %" PRId64 ", got %" PRId64 "\n",
                        row + 1, j + IN + 1, ref[j], fields[j + IN]);
                exit(EXIT_FAILURE);
            }
            expected[tile].field[j][k] = ref[j];
        }
    }
    if (fgetc(f) != EOF || ferror(f) || fclose(f))
        fail("trailing data or read error");
}

static size_t differing_bits(const outputs *x, const outputs *y, size_t n)
{
    size_t bits = 0;
    for (size_t j = 0; j < OUT; ++j) {
        for (size_t i = 0; i < n; ++i) {
            uint64_t diff = (uint64_t)x->field[j][i] ^ (uint64_t)y->field[j][i];
            while (diff) {
                diff &= diff - 1;
                ++bits;
            }
        }
    }
    return bits;
}

static size_t mutations(kernel run)
{
    /* Cross a vector boundary and exercise the three-element scalar tail.
     * All G entries are positive, so a unit edit of O changes trace, and
     * a unit edit of G changes its squared Frobenius norm. */
    enum { N = 11 };
    inputs x;
    outputs want, got;
    size_t count = 0;
    for (size_t i = 0; i < N; ++i) {
        int64_t row[IN], ref[OUT];
        for (size_t j = 0; j < IN; ++j) {
            int64_t v = (int64_t)((i + j) % 5) + 1;
            row[j] = x.field[j][i] = j < 6 ? v : v - 3;
        }
        reference(row, ref);
        for (size_t j = 0; j < OUT; ++j)
            want.field[j][i] = ref[j];
    }
    memset(&got, 0x5a, sizeof(got));
    run(&x, &got, 0, N);
    if (differing_bits(&got, &want, N))
        fail("mutation control");
    for (size_t j = 0; j < OUT; ++j) {
        for (unsigned b = 0; b < 64; ++b) {
            int64_t *word = &got.field[j][b % N];
            int64_t saved = *word;
            uint64_t flipped = (uint64_t)saved ^ (UINT64_C(1) << b);
            memcpy(word, &flipped, sizeof(flipped));
            if (differing_bits(&got, &want, N) != 1)
                fail("missed output bit flip");
            *word = saved;
            ++count;
        }
    }
    for (size_t j = 0; j < IN; ++j) {
        for (size_t i = 0; i < N; ++i) {
            --x.field[j][i];
            run(&x, &got, 0, N);
            if (!differing_bits(&got, &want, N))
                fail("missed input fault");
            ++x.field[j][i];
            ++count;
        }
    }
    return count;
}

static size_t tile_size(size_t t)
{
    size_t remaining = ROWS - t * TILE;
    return remaining < TILE ? remaining : TILE;
}

static void evaluate(kernel run)
{
    for (size_t t = 0; t < TILES; ++t)
        run(&batch[t], &observed[t], 0, tile_size(t));
}

static void check_outputs(void)
{
    for (size_t t = 0; t < TILES; ++t) {
        if (differing_bits(&observed[t], &expected[t], tile_size(t)))
            fail("batch result differs from right-Gram reference");
    }
}

static double now(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts))
        fail("clock unavailable");
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double benchmark(kernel run)
{
    enum { SAMPLES = 7, PASSES = 256 };
    static volatile int64_t sink;
    double samples[SAMPLES];
    evaluate(run);
    for (size_t i = 0; i < SAMPLES; ++i) {
        double start = now();
        for (size_t j = 0; j < PASSES; ++j) {
            evaluate(run);
            sink = observed[j % TILES].field[j % OUT][0];
        }
        double elapsed = now() - start;
        if (!(elapsed > 0))
            fail("timer resolution");
        check_outputs();
        size_t pos = i;
        while (pos && samples[pos - 1] > elapsed) {
            samples[pos] = samples[pos - 1];
            --pos;
        }
        samples[pos] = elapsed;
    }
    (void)sink;
    return samples[SAMPLES / 2] * 1e9 / (PASSES * ROWS);
}

int main(int argc, char **argv)
{
    bool bench = argc == 3 && !strcmp(argv[1], "--bench");
    if (argc != 2 && !bench)
        fail("usage: verify [--bench] data/native.jsonl");

    size_t bad = test_parser(), corrupt = test_polar();
    load_records(argv[argc - 1]);
    engine list[3];
    size_t count = dispatch(list);
    printf("native rows=%d polar=%d outputs=%d parser_mutations=%zu polar_mutations=%zu selected=%s\n",
           ROWS, POLAR, ROWS * OUT, bad, corrupt, list[count - 1].name);
    for (size_t i = 0; i < count; ++i) {
        /* No valid numerator contains this pattern. A missed store must fail. */
        memset(observed, 0x5a, sizeof(observed));
        evaluate(list[i].run);
        check_outputs();
        size_t killed = mutations(list[i].run);
        printf("  %s differing_bits=0 mutations=%zu\n", list[i].name, killed);
    }
    if (bench) {
        double baseline = 0;
        for (size_t i = 0; i < count; ++i) {
            double ns = benchmark(list[i].run);
            if (!i)
                baseline = ns;
            printf("  %s %.3f ns/matrix speedup=%.3fx\n", list[i].name, ns, baseline / ns);
        }
    }
    return EXIT_SUCCESS;
}
