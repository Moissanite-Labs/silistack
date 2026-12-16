#include "replay.h"

#include <stdlib.h>
#include <string.h>

/*
 * At step i, (x,y) -> (x + a y^2 + b/65536, c/256 - y).
 * p holds x, y, ux, uy, vx, vy. Internally y, uy, vx use Q8, all
 * others Q16. Thus no product needs rounding. After 128 steps the
 * Q8 magnitudes are bounded by 65536 + 3*128. Doubled factors fit
 * in signed 32 bits and all Q16 accumulators stay below 2^41.
 */
typedef int64_t word;
typedef struct {
    void (*step)(int, word *, int, int, int);
    void (*push)(int, word *, int);
    void (*pull)(int, word *, int, const word *);
} kernels;

#if defined(__GNUC__) && !defined(__clang__)
#define SCALAR __attribute__((optimize("no-tree-vectorize")))
#else
#define SCALAR
#endif

static SCALAR void scalar_step(int n, word *p, int a, int b, int c)
{
    for (int j = 0; j < n; ++j) {
        word y = p[n + j];
        p[j] += a*y*y + b;
        p[n + j] = c - y;
    }
}

static SCALAR void scalar_push(int n, word *p, int a)
{
    for (int j = 0; j < n; ++j) {
        p[2*n + j] += 2*a*p[n + j]*p[3*n + j];
        p[3*n + j] = -p[3*n + j];
    }
}

static SCALAR void scalar_pull(int n, word *p, int a, const word *activation)
{
    for (int j = 0; j < n; ++j)
        p[5*n + j] = 2*a*activation[j]*p[4*n + j] - p[5*n + j];
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define HAS_DISPATCH 1
#include <immintrin.h>

#define WIDTH 4
#define KERNEL(fn) static __attribute__((target("avx2"))) void avx2_##fn
#define V __m256i
#define LOAD(p) _mm256_loadu_si256((const __m256i_u *)(p))
#define STORE(p, x) _mm256_storeu_si256((__m256i_u *)(p), (x))
#define BROADCAST _mm256_set1_epi64x
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define XOR _mm256_xor_si256
#define MUL _mm256_mul_epi32
#include "lanes.inc"

#define WIDTH 8
#define KERNEL(fn) static __attribute__((target("avx512f"))) void avx512_##fn
#define V __m512i
#define LOAD _mm512_loadu_si512
#define STORE _mm512_storeu_si512
#define BROADCAST _mm512_set1_epi64
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define XOR _mm512_xor_si512
#define MUL _mm512_mul_epi32
#include "lanes.inc"
#else
#define HAS_DISPATCH 0
#endif

static const kernels implementations[] = {
    {scalar_step, scalar_push, scalar_pull},
#if HAS_DISPATCH
    {avx2_step, avx2_push, avx2_pull},
    {avx512_step, avx512_push, avx512_pull},
#endif
};

int ad_supported(int isa)
{
    switch (isa) {
    case AD_SCALAR:
    case AD_AUTO:
        return 1;
#if HAS_DISPATCH
    case AD_AVX2:
        return !!__builtin_cpu_supports("avx2");
    case AD_AVX512F:
        return !!__builtin_cpu_supports("avx512f");
#endif
    default:
        return 0;
    }
}

typedef struct {
    const kernels *ops;
    int length, batch, stride;
    int cursor, want;             /* current time, next reverse endpoint */
    int depth, peak;
    int time[AD_MAX_LENGTH], visits[AD_MAX_LENGTH];
    unsigned char split[AD_MAX_SLOTS+1][AD_MAX_LENGTH+1];
    word *p, *output;
} run;

/* Bellman search. Keep two rows of costs and one byte per split. */
static int plan(run *r, int slots)
{
    int cost[2][AD_MAX_LENGTH+1];
    for (int n = 1; n <= r->length; ++n)
        cost[1][n] = n*(n-1)/2;
    for (int s = 2; s <= slots; ++s) {
        int *curr = cost[s % 2], *prev = cost[(s-1) % 2];
        curr[1] = 0;
        for (int n = 2; n <= r->length; ++n) {
            int best = n*n;
            for (int k = 1; k < n; ++k) {
                int work = k + curr[k] + prev[n-k];
                if (work < best) {
                    best = work;
                    r->split[s][n] = (unsigned char)k;
                }
            }
            curr[n] = best;
        }
    }
    return cost[slots % 2][r->length];
}

/* Six working rows, a one-step tape for y, then (x,y) snapshots. */
static word *snapshot(run *r, int level)
{
    return r->p + (7 + 2*level)*r->stride;
}

static void save(run *r)
{
    r->time[r->depth] = r->cursor;
    memcpy(snapshot(r, r->depth), r->p, 2*(size_t)r->stride*sizeof(word));
    ++r->depth;
    if (r->depth > r->peak)
        r->peak = r->depth;
}

static void restore(run *r)
{
    r->cursor = r->time[r->depth-1];
    memcpy(r->p, snapshot(r, r->depth-1), 2*(size_t)r->stride*sizeof(word));
}

static int sign_at(int i)
{
    return i % 3 == 1 ? -1 : 1;
}

static void advance(run *r)
{
    int i = r->cursor++;
    int n = r->stride;
    ++r->visits[i];
    if (r->want == r->length)
        r->ops->push(n, r->p, sign_at(i));
    r->ops->step(n, r->p, sign_at(i), i%5 - 2, i%7 - 3);
    if (r->cursor == r->length) {
        memcpy(r->output, r->p, (size_t)r->batch*sizeof(word));
        for (int j = 0; j < r->batch; ++j)
            r->output[r->batch + j] = r->p[n + j]*256;
    }
}

static void full_tape(run *r)
{
    while (r->cursor < r->length) {
        save(r);
        advance(r);
    }
    while (r->want > 0) {
        --r->want;
        const word *y = snapshot(r, --r->depth) + r->stride;
        r->ops->pull(r->stride, r->p, sign_at(r->want), y);
    }
}

/*
 * Entry invariant: cursor + count = want, and slots are free.
 * Save the left boundary, reverse the suffix, then release that
 * boundary before recursing into the prefix with all slots available.
 * A single slot forces every turn to start at the same boundary.
 */
static int reverse_segment(run *r, int count, int slots)
{
    if (count < 1 || r->cursor + count != r->want || slots < 1)
        return AD_BAD_SCHEDULE;
    save(r);
    if (count > 1 && slots > 1) {
        int k = r->split[slots][count];
        if (k < 1 || k >= count)
            return AD_BAD_SCHEDULE;
        for (int j = 0; j < k; ++j)
            advance(r);
        if (reverse_segment(r, count-k, slots-1) != AD_OK)
            return AD_BAD_SCHEDULE;
        restore(r);
        --r->depth;
        return reverse_segment(r, k, slots);
    }

    word *y = r->p + 6*r->stride;
    for (int m = count; m > 0; --m) {
        if (m != count)
            restore(r);
        for (int j = 1; j < m; ++j)
            advance(r);
        memcpy(y, r->p + r->stride, (size_t)r->stride*sizeof(word));
        advance(r);
        if (r->cursor != r->want)
            return AD_BAD_SCHEDULE;
        --r->want;
        r->ops->pull(r->stride, r->p, sign_at(r->want), y);
    }
    --r->depth;
    return AD_OK;
}

static int valid(const word *input, int batch)
{
    const word limit = (word)1 << 24;
    for (int row = 0; row < 6; ++row) {
        for (int j = 0; j < batch; ++j) {
            word x = input[row*batch + j];
            if (x < -limit || x > limit)
                return 0;
            if ((row == 1 || row == 3 || row == 4) && x % 256 != 0)
                return 0;
        }
    }
    return 1;
}

int ad_run(int isa, int length, int slots, int batch,
           const word *input, word *output, int stats[4])
{
    if (length < 1 || length > AD_MAX_LENGTH || slots < 0 || slots > AD_MAX_SLOTS ||
        batch < 1 || batch > AD_MAX_BATCH || !input || !output || !stats ||
        isa < AD_SCALAR || isa > AD_AUTO || !valid(input, batch))
        return AD_INVALID;
    if (isa == AD_AUTO) {
        isa = AD_AVX512F;
        while (!ad_supported(isa))
            --isa;
    }
    if (!ad_supported(isa))
        return AD_UNAVAILABLE;

    int n = (batch + 7)/8*8;
    int capacity = slots ? slots : length;
    run r = {.ops = &implementations[isa], .length = length, .batch = batch,
             .stride = n, .want = length, .output = output};
    r.p = malloc((size_t)(7 + 2*capacity)*(size_t)n*sizeof(word));
    if (!r.p)
        return AD_NOMEM;
    memset(r.p, 0, 6*(size_t)n*sizeof(word));
    for (int row = 0; row < 6; ++row) {
        int divisor = (row == 1 || row == 3 || row == 4) ? 256 : 1;
        for (int j = 0; j < batch; ++j)
            r.p[row*n + j] = input[row*batch + j] / divisor;
    }

    int expected = 0, rc = AD_OK;
    if (slots) {
        expected = plan(&r, slots);
        rc = reverse_segment(&r, length, slots);
    } else {
        full_tape(&r);
    }

    int total = 0, worst = 0;
    for (int i = 0; i < length; ++i) {
        int extra = r.visits[i] - 1;
        if (extra < 0)
            rc = AD_BAD_SCHEDULE;
        total += extra;
        if (extra > worst)
            worst = extra;
    }
    if (total != expected || r.depth || r.want || r.peak > capacity)
        rc = AD_BAD_SCHEDULE;
    if (rc == AD_OK) {
        for (int row = 2; row < 6; ++row) {
            int factor = (row == 3 || row == 4) ? 256 : 1;
            for (int j = 0; j < batch; ++j)
                output[row*batch + j] = r.p[row*n + j] * factor;
        }
        stats[0] = total;
        stats[1] = r.peak;
        stats[2] = worst;
        stats[3] = isa;
    }
    free(r.p);
    return rc;
}
