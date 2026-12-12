#include "engine.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BATCHES = 32, EXAMPLES = 256 };
typedef struct {
    const char *name;
    QuantKernel *quant;
    SweepKernel *sweep;
} Engine;

static QuantInput qi;
static SweepInput si;
static QuantResult qr, ref_q;
static SweepResult sr, ref_s;

static int dispatch(Engine engines[3])
{
    int n = 0;
    engines[n++] = (Engine){"scalar", quant_scalar, sweep_scalar};
#ifdef X86_SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = (Engine){"avx2", quant_avx2, sweep_avx2};
    if (__builtin_cpu_supports("avx512f")) {
        if (!half_witness(2047.0f / 256.0f, 0x1p-11f, 0x1p14f)) {
            fputs("binary16 conversion failed\n", stderr);
            exit(EXIT_FAILURE);
        }
        engines[n++] = (Engine){"avx512f", quant_avx512, sweep_avx512};
    }
#endif
    return n;
}

static uint32_t draw(uint32_t count)
{
    static uint32_t x = 0x865dcb23u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x % count;
}

static void generate(int batch)
{
    for (size_t i = 0; i < N; ++i) {
        for (int j = 0; j < G; ++j) {
            qi.w[j][i] = (int)draw(63) - 31;
            qi.e[j][i] = draw(4);
            qi.x[j][i] = ((int)draw(63) - 31) * (1 << qi.e[j][i]);
            si.v[j][i] = j ? draw(64) : 1 + draw(63);
        }
        si.p[i] = 1 + draw(64);
        si.r[i] = 1 + draw((uint32_t)si.p[i]);
        si.a[i] = 1 + draw(4096);
        si.b[i] = 1 + draw(4096);
        if (i % 16 == 0) {
            /* Include the exact kink, even at nonintegral scales. */
            int64_t peak = si.v[0][i];
            for (int j = 1; j < G; ++j)
                if (si.v[j][i] > peak)
                    peak = si.v[j][i];
            si.p[i] = peak;
            si.r[i] = si.v[0][i];
        }
    }
    if (batch != 0)
        return;
    for (int j = 0; j < G; ++j) {
        qi.w[j][0] = 0;
        /* Peak 14 gives all seven positive and all seven negative ties. */
        qi.w[j][1] = j == 7 ? 14 : 2 * j + 1;
        qi.w[j][2] = -qi.w[j][1];
        qi.e[j][1] = qi.e[j][2] = 0;
        qi.x[j][1] = qi.x[j][2] = 1;
        qi.w[j][3] = 31;
        qi.e[j][3] = 3;
        qi.x[j][3] = -248;
        si.v[j][0] = j == 0 ? 1 : 0;
        si.v[j][1] = 63;
    }
    si.p[1] = si.r[1] = 64;
    si.a[1] = si.b[1] = 4096;
}

/* Check the closed RTNE cell and its parity directly, without rerounding.
   Here |7*dot| and |hat7| <= 7*8*248*31. Each scaled weight has residual
   |7*w' - peak*q| <= 124, so |7*dot - hat7| <= 30752, err49 < 2^30. */
static int quant_valid(size_t i)
{
    int peak = 0, dot = 0, hat7 = 0;
    for (int j = 0; j < G; ++j) {
        int s = 1 << qi.e[j][i];
        if (qi.x[j][i] % s)
            return 0;
        int v = abs(qi.w[j][i]) * s;
        if (v > peak)
            peak = v;
        dot += qi.w[j][i] * qi.x[j][i];
    }
    for (int j = 0; j < G; ++j) {
        int q = qr.q[j][i];
        if (q < -7 || q > 7 || (!peak && q != 0))
            return 0;
        int s = 1 << qi.e[j][i];
        int twice = 2 * abs(7 * s * qi.w[j][i] - peak * q);
        if (twice > peak || (twice == peak && q % 2 != 0))
            return 0;
        hat7 += peak * q * qi.x[j][i] / s;
    }
    int err = 7 * dot - hat7;
    return qr.peak[i] == peak && qr.dot[i] == dot && qr.scaled[i] == dot &&
           qr.hat7[i] == hat7 && qr.err49[i] == err * err;
}

static int64_t square(int64_t x)
{
    return x * x;
}

/* 1 <= r <= p <= 64, 1 <= A,B <= 4096, 0 <= v <= 63, u > 0.
   Both cross-products <= 4032^2 * 33554432 < 2^49. Derive the gap
   from each branch separately instead of evaluating the trial proxy. */
static int sweep_valid(size_t i)
{
    int64_t half[2] = {0, 0}, parent = 0, m = 0;
    for (int j = 0; j < G; ++j) {
        const int64_t v = si.v[j][i];
        if (v > half[j / (G / 2)])
            half[j / (G / 2)] = v;
        if (v > parent)
            parent = v;
        if (j && v > m)
            m = v;
    }
    const int64_t u = si.v[0][i], a = si.a[i], b = si.b[i];
    const int64_t p = si.p[i], r = si.r[i];
    const int64_t best = a * square(p * r * u) + b * square(p * r * parent);
    const int64_t gap = p * u < r * m
        ? a * square(r) * (square(m * r) - square(u * p))
        : b * square(p) * (square(u * p) - square(parent * r));
    return sr.left[i] == half[0] && sr.right[i] == half[1] && sr.parent[i] == parent &&
           sr.failed[i] == 0 && gap >= 0 && (gap == 0) == (p * u == r * parent) &&
           sr.best[i] == best && sr.trial[i] == best + gap;
}

static int mutations(void)
{
    int killed = 0;
    int32_t *quant[] = {&qr.peak[1], &qr.dot[1], &qr.scaled[1], &qr.hat7[1], &qr.err49[1]};
    int64_t *sweep[] = {&sr.left[1], &sr.right[1], &sr.parent[1],
                        &sr.best[1], &sr.trial[1], &sr.failed[1]};
    for (int j = 0; j < G; ++j) {
        qr.q[j][1] ^= 1;
        killed += !quant_valid(1);
        qr.q[j][1] ^= 1;
    }
    for (size_t j = 0; j < sizeof quant / sizeof *quant; ++j) {
        *quant[j] ^= 1;
        killed += !quant_valid(1);
        *quant[j] ^= 1;
    }
    for (size_t j = 0; j < sizeof sweep / sizeof *sweep; ++j) {
        *sweep[j] ^= 1;
        killed += !sweep_valid(1);
        *sweep[j] ^= 1;
    }
    /* Corrupt an even tie and recompute the downstream fields consistently. */
    qr.q[0][1] = 1;
    qr.hat7[1] += 14;
    qr.err49[1] = (int32_t)square(7 * qr.dot[1] - qr.hat7[1]);
    killed += !quant_valid(1);
    qr = ref_q;
    /* Preserve both the gap and the inequality at the exact kink. */
    ++sr.best[1];
    ++sr.trial[1];
    killed += !sweep_valid(1);
    sr = ref_s;
    if (killed != G + 5 + 6 + 2 || !quant_valid(1) || !sweep_valid(1)) {
        fputs("native mutation survived or restoration failed\n", stderr);
        exit(EXIT_FAILURE);
    }
    return killed;
}

static double benchmark(const Engine *engine, int sweep)
{
    enum { REPEATS = 96, SAMPLES = 7 };
    static volatile int64_t sink;
    double ns[SAMPLES];
    for (int k = -1; k < SAMPLES; ++k) {
        clock_t start = clock();
        for (int i = 0; i < REPEATS; ++i) {
            if (sweep) {
                engine->sweep(&si, &sr, 0);
                sink = sr.trial[i];
            } else {
                engine->quant(&qi, &qr, 0);
                sink = qr.err49[i];
            }
        }
        clock_t end = clock();
        if (start == (clock_t)-1 || end <= start || sink < 0) {
            fputs("invalid timing sample\n", stderr);
            exit(EXIT_FAILURE);
        }
        if (k < 0)
            continue;
        double value = 1e9 * (end - start) / CLOCKS_PER_SEC / (N * REPEATS);
        int pos = k;
        while (pos && ns[pos - 1] > value) {
            ns[pos] = ns[pos - 1];
            --pos;
        }
        ns[pos] = value;
    }
    return ns[SAMPLES / 2];
}

static void export_results(void)
{
    for (int i = 0; i < EXAMPLES; ++i) {
        fputs("{\"w\":[", stdout);
        for (int j = 0; j < G; ++j)
            printf("%s%" PRId32, j ? "," : "", qi.w[j][i]);
        fputs("],\"s\":[", stdout);
        for (int j = 0; j < G; ++j)
            printf("%s%d", j ? "," : "", 1 << qi.e[j][i]);
        fputs("],\"x\":[", stdout);
        for (int j = 0; j < G; ++j)
            printf("%s%" PRId32, j ? "," : "", qi.x[j][i]);
        fputs("],\"q\":[", stdout);
        for (int j = 0; j < G; ++j)
            printf("%s%" PRId32, j ? "," : "", qr.q[j][i]);
        fputs("],\"v\":[", stdout);
        for (int j = 0; j < G; ++j)
            printf("%s%" PRId64, j ? "," : "", si.v[j][i]);
        printf("],\"dot\":%" PRId32 ",\"hat7\":%" PRId32 ",\"err49\":%" PRId32,
               qr.dot[i], qr.hat7[i], qr.err49[i]);
        printf(",\"p\":%" PRId64 ",\"r\":%" PRId64 ",\"A\":%" PRId64 ",\"B\":%" PRId64,
               si.p[i], si.r[i], si.a[i], si.b[i]);
        printf(",\"left\":%" PRId64 ",\"right\":%" PRId64 ",\"parent\":%" PRId64,
               sr.left[i], sr.right[i], sr.parent[i]);
        printf(",\"best\":%" PRId64 ",\"trial\":%" PRId64 "}\n", sr.best[i], sr.trial[i]);
    }
}

int main(int argc, char **argv)
{
    const int bench = argc == 2 && strcmp(argv[1], "--bench") == 0;
    const int dump = argc == 2 && strcmp(argv[1], "--export") == 0;
    if (argc != 1 && !bench && !dump) {
        fputs("usage: verifier [--bench|--export]\n", stderr);
        return EXIT_FAILURE;
    }
    Engine engines[3];
    int count = dispatch(engines), killed = 0;
    int64_t total = 0;
    for (int batch = 0; batch < BATCHES; ++batch) {
        generate(batch);
        for (int k = 0; k < count; ++k) {
            memset(&qr, 0x55, sizeof qr);
            memset(&sr, 0x55, sizeof sr);
            engines[k].quant(&qi, &qr, 0);
            engines[k].sweep(&si, &sr, 0);
            for (size_t i = 0; i < N; ++i) {
                if (!quant_valid(i) || !sweep_valid(i)) {
                    fprintf(stderr, "%s failed at batch=%d group=%zu\n", engines[k].name, batch, i);
                    return EXIT_FAILURE;
                }
                if (k == 0)
                    total += qr.err49[i];
            }
            if (k == 0) {
                ref_q = qr;
                ref_s = sr;
            } else if (memcmp(&qr, &ref_q, sizeof qr) || memcmp(&sr, &ref_s, sizeof sr)) {
                fprintf(stderr, "%s differs at batch=%d\n", engines[k].name, batch);
                return EXIT_FAILURE;
            }
            if (!batch && !dump)
                killed += mutations();
        }
        if (dump) {
            export_results();
            return fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
        }
    }
    printf("native quant=%d sweep=%d sum_err49=%" PRId64 " differing_bits=0 mutations=%d paths=",
           BATCHES * N, BATCHES * N, total, killed);
    for (int k = 0; k < count; ++k)
        printf("%s%s", k ? "," : "", engines[k].name);
    putchar('\n');
    if (bench) {
        for (int sweep = 0; sweep <= 1; ++sweep) {
            double baseline = 0;
            for (int k = 0; k < count; ++k) {
                double ns = benchmark(&engines[k], sweep);
                if (!k)
                    baseline = ns;
                printf("%s %s %.3f ns/group %.3fx\n", sweep ? "sweep" : "quant",
                       engines[k].name, ns, baseline / ns);
            }
        }
    }
    return EXIT_SUCCESS;
}
