/* Self-contained exact integer verification and CPU-time microbenchmarks. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if (defined(__x86_64__) || defined(__i386__)) && !defined(SCALAR_ONLY)
#include <immintrin.h>
#define SIMD 1
#else
#define SIMD 0
#endif

typedef int64_t I;
enum { BATCH = 3, HEADS = 8, DIM = 97, TOKENS = 257, ROWS = 2051, ENTRIES = 6 };
static int heads, tokens, dim, rows;

static I queries[BATCH][HEADS][DIM], keys[BATCH][DIM][TOKENS];
static I copies[BATCH][HEADS][DIM][TOKENS];
static I batch_size[ROWS], context[ROWS], width[ROWS], query_count[ROWS],
         groups[ROWS], sharing[ROWS], bytes_per[ROWS], peak_num[ROWS], peak_den[ROWS];
static I matrix[HEADS][ENTRIES][ROWS], candidate[ENTRIES][ROWS];

typedef struct {
    I shared[BATCH][HEADS][TOKENS], replicated[BATCH][HEADS][TOKENS];
    I flops[ROWS], bytes[ROWS], ai_num[ROWS], ai_den[ROWS], ridge[ROWS];
    I loss[ROWS], minimum[ROWS], gap[ROWS];
} Results;
static Results got, expected;

#define LANES 1
#define ATTR
#define V I
#define FN(name) scalar_##name
#define LOAD(p) (*(p))
#define STORE(p,x) (*(p) = (x))
#define ADD(a,b) ((a) + (b))
#define SUB(a,b) ((a) - (b))
#define SET(x) ((I)(x))
#define MUL(a,b) ((a) * (b))
#include "kernels.h"

#if SIMD
#define LANES 4
#define ATTR __attribute__((target("avx2")))
#define V __m256i
#define FN(name) avx2_##name
#define LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define STORE(p,x) _mm256_storeu_si256((__m256i *)(p), x)
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define SET _mm256_set1_epi64x
#define MUL _mm256_mul_epi32
#include "kernels.h"

#define LANES 8
#define ATTR __attribute__((target("avx512f")))
#define V __m512i
#define FN(name) avx512_##name
#define LOAD _mm512_loadu_si512
#define STORE _mm512_storeu_si512
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define SET _mm512_set1_epi64
#define MUL _mm512_mul_epi32
#include "kernels.h"
#endif

typedef void (*Kernel)(int);
enum { SHARED, REPLICATED, ROOF, CENTROID, KERNELS };
typedef struct {
    const char *name;
    Kernel run[KERNELS];
} Engine;

static const Engine scalar = {
    "scalar", {scalar_shared, scalar_replicated, scalar_roof, scalar_centroid}
};
#if SIMD
static const Engine avx2 = {
    "AVX2", {avx2_shared, avx2_replicated, avx2_roof, avx2_centroid}
};
static const Engine avx512 = {
    "AVX-512F", {avx512_shared, avx512_replicated, avx512_roof, avx512_centroid}
};
#endif

static int detect(const Engine **engines)
{
    int n = 0;
    engines[n++] = &scalar;
#if SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = &avx2;
    if (__builtin_cpu_supports("avx512f"))
        engines[n++] = &avx512;
#endif
    return n;
}

static void require(bool valid, const char *what)
{
    if (!valid) {
        fprintf(stderr, "native verification failed (%s) g=%d S=%d d=%d n=%d\n",
                what, heads, tokens, dim, rows);
        exit(EXIT_FAILURE);
    }
}

/* Fixed stream. The top 32 bits vary even when the limit is a power of two. */
static uint64_t state;

static I sample(unsigned limit)
{
    state = state * UINT64_C(6364136223846793005) + 1;
    return (I)((state >> 32) % limit);
}

static void generate(void)
{
    for (int m = 0; m < BATCH; ++m)
        for (int j = 0; j < dim; ++j) {
            for (int t = 0; t < tokens; ++t)
                keys[m][j][t] = sample(2097153) - 1048576;
            if (m == 0)
                keys[m][j][0] = -1048576;
            for (int h = 0; h < heads; ++h) {
                queries[m][h][j] = sample(2097153) - 1048576;
                if (m == 0 && h == 0)
                    queries[m][h][j] = 1048576;
                else if (m == 0 && j == 0)
                    queries[m][h][j] = h;
                memcpy(copies[m][h][j], keys[m][j], (size_t)tokens * sizeof(I));
            }
        }

    for (int i = 0; i < rows; ++i) {
        batch_size[i] = 1 + sample(16);
        context[i] = 1 + sample(131072);
        width[i] = 1 + sample(512);
        groups[i] = 1 + sample(32);
        sharing[i] = 1 + sample(8);
        bytes_per[i] = 1 << (i % 3);
        peak_num[i] = 1 + sample(1024);
        peak_den[i] = 1 + sample(32);
        if (i == 0) {
            /* Maximum volume, MHA, memory wall. */
            batch_size[i] = 16;
            context[i] = 131072;
            width[i] = 512;
            groups[i] = 32;
            sharing[i] = 1;
            peak_num[i] = 1024;
        } else if (i == 1) {
            /* MQA, compute wall. */
            groups[i] = 1;
            sharing[i] = 8;
            peak_num[i] = 1;
        } else if (i % 11 == 2) {
            peak_num[i] = 2 * sharing[i];
            peak_den[i] = bytes_per[i];
        }
        query_count[i] = sharing[i] * groups[i];
        for (int j = 0; j < ENTRIES; ++j) {
            candidate[j][i] = i < 2 ? 8191 : sample(16383) - 8191;
            for (int h = 0; h < heads; ++h) {
                I x = sample(16383) - 8191;
                if (i < 2)
                    x = i == 0 ? 8191 : -8191;
                if (i == 2) {
                    /* Distinct heads with zero mean and zero excess loss. */
                    x = (2 * h + 1 - heads) * 1000;
                    candidate[j][i] = 0;
                }
                matrix[h][j][i] = x;
            }
        }
    }
}

/* The oracle uses no kernel operations. It indexes the original key, divides
 * total work by actual traffic, and forms all unordered head pairs. */
static void reference(void)
{
    memset(&expected, 0xa5, sizeof expected);
    for (int m = 0; m < BATCH; ++m)
        for (int h = 0; h < heads; ++h)
            for (int t = 0; t < tokens; ++t) {
                I dot = 0;
                for (int j = dim - 1; j >= 0; --j)
                    dot += queries[m][h][j] * keys[m][j][t];
                expected.shared[m][h][t] = dot;
                expected.replicated[m][h][t] = dot;
            }

    for (int i = 0; i < rows; ++i) {
        const I f = 4 * query_count[i] * width[i] * context[i] * batch_size[i];
        const I b = 2 * groups[i] * width[i] * bytes_per[i] * context[i] * batch_size[i];
        expected.flops[i] = f;
        expected.bytes[i] = b;
        expected.ai_num[i] = f * bytes_per[i] / b;
        expected.ai_den[i] = bytes_per[i];
        expected.ridge[i] = f * peak_den[i] - b * peak_num[i];
        require(f * bytes_per[i] == b * 2 * sharing[i], "AI identity");
        const I test = 2 * sharing[i] * peak_den[i] - bytes_per[i] * peak_num[i];
        require((expected.ridge[i] > 0) == (test > 0) &&
                (expected.ridge[i] < 0) == (test < 0), "ridge classification");

        I loss = 0, minimum = 0;
        for (int h = 0; h < heads; ++h)
            for (int j = 0; j < ENTRIES; ++j) {
                const I x = matrix[h][j][i];
                const I diff = x - candidate[j][i];
                loss += diff * diff;
                for (int k = 0; k < h; ++k) {
                    const I pair = x - matrix[k][j][i];
                    minimum += pair * pair;
                }
            }
        expected.loss[i] = heads * loss;
        expected.minimum[i] = minimum;
        expected.gap[i] = heads * loss - minimum;
        require(expected.gap[i] >= 0, "negative gap");
    }
}

static bool matches(void)
{
#define SAME(field) (memcmp(&got.field, &expected.field, sizeof got.field) == 0)
    return SAME(shared) && SAME(replicated) && SAME(flops) && SAME(bytes) &&
           SAME(ai_num) && SAME(ai_den) && SAME(ridge) &&
           SAME(loss) && SAME(minimum) && SAME(gap);
#undef SAME
}

static unsigned mutate(const Engine *engine)
{
    const int m = BATCH - 1, h = heads - 1, t = tokens - 1, i = rows - 1;
    I *fields[] = {
        &got.shared[m][h][t], &got.replicated[m][h][t],
        &got.flops[i], &got.bytes[i], &got.ai_num[i], &got.ai_den[i], &got.ridge[i],
        &got.loss[i], &got.minimum[i], &got.gap[i]
    };
    unsigned count = 0;
    for (size_t j = 0; j < sizeof fields / sizeof *fields; ++j) {
        for (int bit = 0; bit <= 42; bit += 42) {
            *fields[j] ^= INT64_C(1) << bit;
            require(!matches(), "undetected result bit flip");
            *fields[j] ^= INT64_C(1) << bit;
            ++count;
        }
    }
    /* Fault the inputs after freezing the oracle, then rerun the affected
     * kernel. A changed key alters at least one dot since q[0] is nonzero. */
    I *inputs[KERNELS] = {
        &keys[0][0][0], &copies[0][0][0][0], &sharing[0], &candidate[0][0]
    };
    for (int j = 0; j < KERNELS; ++j) {
        const I saved = *inputs[j];
        *inputs[j] = saved == 1 ? 2 : 1;
        engine->run[j](0);
        require(!matches(), "undetected input mutation");
        if (j == SHARED || j == REPLICATED) {
            /* A shared perturbation reaches the whole group. A change to
             * copy zero must affect that head alone. */
            const int affected = j == SHARED ? heads : 1;
            I (*dots)[TOKENS] = j == SHARED ? expected.shared[0] : expected.replicated[0];
            for (int k = 0; k < affected; ++k)
                dots[k][0] += queries[0][k][0] * (*inputs[j] - saved);
            require(matches(), "incorrect key sharing");
            for (int k = 0; k < affected; ++k)
                dots[k][0] -= queries[0][k][0] * (*inputs[j] - saved);
        }
        *inputs[j] = saved;
        engine->run[j](0);
        require(matches(), "failed to restore inputs");
        ++count;
    }
    return count;
}

static void verify(const Engine *engine)
{
    /* Exercise sub-vector batches, aligned lengths, scalar tails and every
     * group width. The last profile is also the benchmark problem. */
    static const struct { int g, s, d, n; } cases[] = {
        {1, 1, 1, 1}, {2, 3, 7, 3}, {3, 4, 5, 4}, {4, 7, 9, 7},
        {5, 8, 11, 8}, {6, 9, 16, 9}, {7, 31, 15, 31},
        {8, TOKENS, DIM, ROWS}, {8, 256, 64, 2048}
    };
    state = 11;
    const size_t count = sizeof cases / sizeof *cases;
    unsigned dots = 0, records = 0, faults = 0;
    for (size_t k = 0; k < count; ++k) {
        heads = cases[k].g;
        tokens = cases[k].s;
        dim = cases[k].d;
        rows = cases[k].n;
        generate();
        reference();
        memset(&got, 0xa5, sizeof got);
        for (int j = 0; j < KERNELS; ++j)
            engine->run[j](0);
        require(matches(), engine->name);
        faults += mutate(engine);
        dots += (unsigned)(BATCH * heads * tokens);
        records += (unsigned)rows;
    }
    printf("native %s cases=%zu dot_pairs=%u roof=%u centroid=%u "
           "differing_bits=0 mutations_rejected=%u\n",
           engine->name, count, dots, records, records, faults);
}

/* Report median process CPU time per call. The observable sample prevents
 * consecutive identical invocations from being elided. */
static volatile I sink;

static double measure(Kernel kernel, const I *sample_value, int repetitions)
{
    const clock_t start = clock();
    for (int j = 0; j < repetitions; ++j) {
        kernel(0);
        sink ^= *sample_value;
    }
    const clock_t stop = clock();
    require(start != (clock_t)-1 && stop != (clock_t)-1 && stop >= start, "CPU clock");
    return (double)(stop - start) / CLOCKS_PER_SEC;
}

static double median(Kernel kernel, const I *sample_value)
{
    int repetitions = 1;
    while (measure(kernel, sample_value, repetitions) < 0.004) {
        require(repetitions < (1 << 24), "timer resolution");
        repetitions *= 2;
    }
    double times[7];
    for (int k = 0; k < 7; ++k) {
        const double ns = measure(kernel, sample_value, repetitions) * 1e9 / repetitions;
        int j = k;
        while (j > 0 && times[j - 1] > ns) {
            times[j] = times[j - 1];
            --j;
        }
        times[j] = ns;
        require(matches(), "benchmark output");
    }
    require(times[3] > 0, "zero median");
    return times[3];
}

static void benchmark(const Engine **engines, int count)
{
    const I *samples[] = { &got.shared[0][0][0], &got.replicated[0][0][0],
                           &got.ridge[0], &got.gap[0] };
    const char *names[] = {"shared", "replicated", "roof", "centroid"};
    printf("benchmark B=%d g=%d d=%d S=%d rows=%d entries=%d\n",
           BATCH, heads, dim, tokens, rows, ENTRIES);
    for (int j = 0; j < KERNELS; ++j) {
        double baseline = 0;
        for (int k = 0; k < count; ++k) {
            const double ns = median(engines[k]->run[j], samples[j]);
            if (k == 0)
                baseline = ns;
            printf("%-10s %-8s %10.1f ns/batch %5.2fx vs scalar\n",
                   names[j], engines[k]->name, ns, baseline / ns);
        }
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0)) {
        fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const Engine *engines[3];
    const int count = detect(engines);
    printf("native dispatch=%s\n", engines[count - 1]->name);
    for (int k = 0; k < count; ++k)
        verify(engines[k]);
    if (argc == 2)
        benchmark(engines, count);
    return EXIT_SUCCESS;
}
