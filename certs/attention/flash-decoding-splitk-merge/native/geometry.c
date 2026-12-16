#include "engine.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

enum { LANES = 128, COMBINATIONS = 4 * 4 * 4 * 4 * 7 * 3,
       GRID = COMBINATIONS * 5, ROWS = GRID + 2 * COMBINATIONS };
enum { ACTIVE, SATURATION, KV, REDUCTION, FIRST_N, BELOW, FIELDS };

/* b, h, g and d encode log2(B), log2(H), log2(G) and log2(dimension).
   The ratios use a single KV read per group and two scalars per split. */
typedef struct {
    _Alignas(64) int64_t sm[LANES], b[LANES], h[LANES], g[LANES];
    int64_t n[LANES], p[LANES], d[LANES];
} Inputs;

typedef struct {
    _Alignas(64) int64_t field[FIELDS][LANES];
} Outputs;

typedef void (*Kernel)(const Inputs *, Outputs *);

static struct {
    Inputs input;
    Outputs expected;
} batches[ROWS / LANES];

_Static_assert(GRID % LANES == 0 && ROWS % LANES == 0, "incomplete batch");

/* A quotient-based oracle checks both adjacent integers at each boundary.
   Include N = first - 1 and N = first even when neither occurs on the grid. */
static int prepare(void)
{
    static const int sms[] = {80, 108, 132, 144};
    static const int lengths[] = {1024, 4096, 16384, 65536, 131072};
    for (int row = 0; row < ROWS; ++row) {
        Inputs *in = &batches[row / LANES].input;
        Outputs *ref = &batches[row / LANES].expected;
        int i = row % LANES;
        /* 3313 is coprime to COMBINATIONS. Mix neighboring vector lanes. */
        int key = (row * 3313) % COMBINATIONS;
        in->sm[i] = sms[key % 4];
        key /= 4;
        in->b[i] = key % 4;
        key /= 4;
        in->h[i] = 3 + key % 4;
        key /= 4;
        in->g[i] = key % 4;
        key /= 4;
        in->p[i] = INT64_C(1) << (key % 7);
        in->d[i] = 6 + key / 7;

        int64_t sm = in->sm[i], p = in->p[i];
        int64_t b = INT64_C(1) << in->b[i];
        int64_t h = INT64_C(1) << in->h[i];
        int64_t g = INT64_C(1) << in->g[i];
        int64_t d = INT64_C(1) << in->d[i];
        int64_t queries = b * h;
        int64_t star = (sm + queries - 1) / queries;
        int64_t bytes = 2 * 2 * b * (h / g) * d;
        int64_t red = 2 * 4 * queries * p * (d + 2);
        int64_t first = 20 * red / bytes + 1;
        int64_t n = row < GRID ? lengths[row / COMBINATIONS]
                               : first - 1 + (row - GRID) / COMBINATIONS;
        in->n[i] = n;
        ref->field[ACTIVE][i] = p >= star ? sm : queries * p;
        ref->field[SATURATION][i] = star;
        ref->field[KV][i] = bytes * n;
        ref->field[REDUCTION][i] = red;
        ref->field[FIRST_N][i] = first;
        ref->field[BELOW][i] = n >= first;
        if (queries * (star - 1) >= sm || queries * star < sm ||
            bytes * (first - 1) > 20 * red || bytes * first <= 20 * red) {
            fprintf(stderr, "geometry oracle failed at row %d\n", row);
            return 1;
        }
    }
    return 0;
}

static void scalar(const Inputs *in, Outputs *out)
{
    for (int i = 0; i < LANES; ++i) {
        int64_t q = in->b[i] + in->h[i];
        int64_t stride = 2 + q - in->g[i] + in->d[i];
        int64_t work = in->p[i] << q;
        int64_t kv = in->n[i] << stride;
        int64_t red = work * (16 + (INT64_C(8) << in->d[i]));
        out->field[ACTIVE][i] = work < in->sm[i] ? work : in->sm[i];
        out->field[SATURATION][i] = 1 + ((in->sm[i] - 1) >> q);
        out->field[KV][i] = kv;
        out->field[REDUCTION][i] = red;
        out->field[FIRST_N][i] = 1 + ((20 * red) >> stride);
        out->field[BELOW][i] = kv > 20 * red;
    }
}

#if defined(__x86_64__) || defined(__i386__)
/* Each unsigned widening multiply consumes the low 32 bits of each lane.
   work <= 32768, 8(d+2) <= 2064 and red <= 67633152. KV reaches 2^36
   bytes and always stays in 64-bit lanes. All shift counts are <= 19. */
__attribute__((target("avx2")))
static void avx2(const Inputs *in, Outputs *out)
{
    const __m256i one = _mm256_set1_epi64x(1);
    for (int i = 0; i < LANES; i += 4) {
#define LOAD(x) _mm256_load_si256((const __m256i *)&in->x[i])
#define STORE(k, v) _mm256_store_si256((__m256i *)&out->field[k][i], v)
        __m256i sm = LOAD(sm);
        __m256i q = _mm256_add_epi64(LOAD(b), LOAD(h));
        __m256i stride = _mm256_add_epi64(_mm256_sub_epi64(q, LOAD(g)),
                                          _mm256_add_epi64(LOAD(d), _mm256_set1_epi64x(2)));
        __m256i work = _mm256_sllv_epi64(LOAD(p), q);
        __m256i kv = _mm256_sllv_epi64(LOAD(n), stride);
        __m256i partial = _mm256_sllv_epi64(_mm256_set1_epi64x(8), LOAD(d));
        __m256i red = _mm256_mul_epu32(work, _mm256_add_epi64(partial, _mm256_set1_epi64x(16)));
        __m256i scaled = _mm256_mul_epu32(red, _mm256_set1_epi64x(20));
        __m256i floor = _mm256_srlv_epi64(_mm256_sub_epi64(sm, one), q);
        STORE(ACTIVE, _mm256_blendv_epi8(work, sm, _mm256_cmpgt_epi64(work, sm)));
        STORE(SATURATION, _mm256_add_epi64(one, floor));
        STORE(KV, kv);
        STORE(REDUCTION, red);
        STORE(FIRST_N, _mm256_add_epi64(one, _mm256_srlv_epi64(scaled, stride)));
        STORE(BELOW, _mm256_and_si256(one, _mm256_cmpgt_epi64(kv, scaled)));
#undef STORE
#undef LOAD
    }
}

__attribute__((target("avx512f")))
static void avx512f(const Inputs *in, Outputs *out)
{
    const __m512i one = _mm512_set1_epi64(1);
    for (int i = 0; i < LANES; i += 8) {
#define LOAD(x) _mm512_load_si512(&in->x[i])
#define STORE(k, v) _mm512_store_si512(&out->field[k][i], v)
        __m512i sm = LOAD(sm);
        __m512i q = _mm512_add_epi64(LOAD(b), LOAD(h));
        __m512i stride = _mm512_add_epi64(_mm512_sub_epi64(q, LOAD(g)),
                                          _mm512_add_epi64(LOAD(d), _mm512_set1_epi64(2)));
        __m512i work = _mm512_sllv_epi64(LOAD(p), q);
        __m512i kv = _mm512_sllv_epi64(LOAD(n), stride);
        __m512i partial = _mm512_sllv_epi64(_mm512_set1_epi64(8), LOAD(d));
        __m512i red = _mm512_mul_epu32(work, _mm512_add_epi64(partial, _mm512_set1_epi64(16)));
        __m512i scaled = _mm512_mul_epu32(red, _mm512_set1_epi64(20));
        __m512i floor = _mm512_srlv_epi64(_mm512_sub_epi64(sm, one), q);
        STORE(ACTIVE, _mm512_min_epi64(work, sm));
        STORE(SATURATION, _mm512_add_epi64(one, floor));
        STORE(KV, kv);
        STORE(REDUCTION, red);
        STORE(FIRST_N, _mm512_add_epi64(one, _mm512_srlv_epi64(scaled, stride)));
        STORE(BELOW, _mm512_maskz_mov_epi64(_mm512_cmpgt_epi64_mask(kv, scaled), one));
#undef STORE
#undef LOAD
    }
}
#endif

typedef struct {
    const char *name;
    Kernel run;
} Engine;

static int engines(Engine list[3])
{
    int count = 0;
    list[count++] = (Engine){"scalar", scalar};
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        list[count++] = (Engine){"AVX2", avx2};
    else
        puts("geometry AVX2 skipped (unsupported)");
    if (__builtin_cpu_supports("avx512f"))
        list[count++] = (Engine){"AVX-512F", avx512f};
    else
        puts("geometry AVX-512F skipped (unsupported)");
#else
    puts("geometry AVX2 skipped (unsupported)");
    puts("geometry AVX-512F skipped (unsupported)");
#endif
    return count;
}

static int equal(const Outputs *a, const Outputs *b)
{
    uint64_t diff = 0;
    for (int k = 0; k < FIELDS; ++k)
        for (int i = 0; i < LANES; ++i)
            diff |= (uint64_t)a->field[k][i] ^ (uint64_t)b->field[k][i];
    return diff == 0;
}

/* Corrupt each output and change one valid split count per lane. */
static int mutate(Kernel run)
{
    Inputs in = batches[0].input;
    const Outputs *ref = &batches[0].expected;
    Outputs out;
    run(&in, &out);
    int detected = 0;
    for (int lane = 0; lane < LANES; ++lane) {
        for (int k = 0; k < FIELDS; ++k) {
            int pos = (lane + k) % 64;
            int64_t bit = pos == 63 ? INT64_MIN : INT64_C(1) << pos;
            out.field[k][lane] ^= bit;
            detected += !equal(&out, ref);
            out.field[k][lane] ^= bit;
        }
        in.p[lane] = in.p[lane] == 1 ? 2 : in.p[lane] / 2;
        run(&in, &out);
        detected += !equal(&out, ref);
        in.p[lane] = batches[0].input.p[lane];
        run(&in, &out);
        if (!equal(&out, ref))
            return -1;
    }
    return detected;
}

int check_geometry(void)
{
    if (prepare())
        return 1;
    Engine list[3];
    int count = engines(list);
    for (int k = 0; k < count; ++k) {
        Outputs out;
        for (int i = 0; i < ROWS / LANES; ++i) {
            memset(&out, 0xff, sizeof out);
            list[k].run(&batches[i].input, &out);
            if (!equal(&out, &batches[i].expected)) {
                fprintf(stderr, "geometry %s failed at batch %d\n", list[k].name, i);
                return 1;
            }
        }
        int total = LANES * (FIELDS + 1);
        int detected = mutate(list[k].run);
        if (detected != total) {
            fprintf(stderr, "geometry %s failed mutation check (%d/%d)\n",
                    list[k].name, detected, total);
            return 1;
        }
        printf("geometry %s grid=%d edges=%d differing_bits=0 mutations=%d/%d\n",
               list[k].name, GRID, ROWS - GRID, detected, total);
    }
    return 0;
}

/* Reuse each packed tile in cache. Load the function pointer on each call
   and consume a rotating result lane so repeats survive optimization. */
static double median(Kernel run)
{
    Kernel volatile invoke = run;
    volatile uint64_t sink = 0;
    enum { REPEATS = 256, TRIALS = 7 };
    double samples[TRIALS];
    Outputs out;
    invoke(&batches[0].input, &out);
    for (int trial = 0; trial < TRIALS; ++trial) {
        double start = seconds();
        for (int i = 0; i < GRID / LANES; ++i) {
            for (int j = 0; j < REPEATS; ++j) {
                invoke(&batches[i].input, &out);
                sink ^= (uint64_t)out.field[KV][j % LANES];
            }
        }
        double elapsed = seconds() - start;
        int j = trial;
        while (j && samples[j - 1] > elapsed) {
            samples[j] = samples[j - 1];
            --j;
        }
        samples[j] = elapsed;
    }
    (void)sink;
    return samples[TRIALS / 2] * 1e9 / (GRID * REPEATS);
}

int bench_geometry(void)
{
    if (prepare())
        return 1;
    Engine list[3];
    int count = engines(list);
    double baseline = 0;
    for (int k = 0; k < count; ++k) {
        double ns = median(list[k].run);
        if (ns <= 0)
            return 1;
        if (k == 0)
            baseline = ns;
        printf("bench geometry %s median7=%.3f ns/row speedup=%.2fx\n",
               list[k].name, ns, baseline / ns);
    }
    return 0;
}
