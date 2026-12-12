#include "engine.h"
#include <string.h>

/* Use separate scalar state and control flow as a reference for each lane. */
static void scalar_schedule(const Job *job, const Tile *tile, Report *out)
{
    for (size_t r = 0; r < tile->lanes; ++r) {
        int64_t finish = 0, live = 0, peak = 0, busy = 0;
        int bad = 0;
        for (size_t i = 0; i < job->length; ++i) {
            const Step *s = tile->steps + i;
            int64_t start = s->start[r];
            bad |= (start < finish) | (start < s->local[r]) | (start < s->remote[r]);
            finish = s->end[r];
            bad |= finish - start != s->duration[r];
            bad |= (int)job->attached & (s->delta[r] < 0) & (s->local[r] != start);
            busy += s->duration[r];
            live += s->delta[r];
            bad |= live < 0;
            if (live > peak)
                peak = live;
        }
        out->finish[r] = finish;
        out->peak[r] = peak;
        out->idle[r] = job->span - busy;
        out->left[r] = out->idle[r] * job->denominator;
        out->right[r] = job->span * job->numerator;
        bad |= live != 0 || peak != tile->expected[r] || finish > job->span;
        bad |= out->left[r] != out->right[r];
        out->invalid[r] = bad ? -1 : 0;
    }
}

static Sums scalar_gradient(const Job *job)
{
    Sums sums = {0, 0};
    for (size_t i = 0; i < job->m; ++i) {
        sums.natural += job->natural[i];
        sums.ordered += job->ordered[i];
    }
    return sums;
}

#if defined(__i386__) || defined(__x86_64__)
#define WIDTH 4
#define ISA "avx2"
#define SCHEDULE avx2_schedule
#define GRADIENT avx2_gradient
#include "wide.inc"

#define WIDTH 8
#define ISA "avx512f"
#define SCHEDULE avx512_schedule
#define GRADIENT avx512_gradient
#include "wide.inc"
#endif

size_t dispatch(Kernel available[3])
{
    size_t n = 0;
    available[n++] = (Kernel){"scalar", scalar_schedule, scalar_gradient};
#if defined(__i386__) || defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        available[n++] = (Kernel){"AVX2", avx2_schedule, avx2_gradient};
    if (__builtin_cpu_supports("avx512f"))
        available[n++] = (Kernel){"AVX-512F", avx512_schedule, avx512_gradient};
#endif
    return n;
}
