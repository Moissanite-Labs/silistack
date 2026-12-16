#include "engine.h"

void scalar(const batch *in, results *out)
{
    for (int i = 0; i < LANES; ++i) {
        const int64_t p = in->arg[P][i];
        int64_t any = 0;
        int base = 0;
        for (int b = 1; b <= p; ++b) {
            int slot = base;
            base += 1 + (LIMIT - 1) / b;
            int64_t done = 0, kv = 0, elapsed = 0, worst = 0;
            while (done < p) {
                const int64_t n = p - done < b ? p - done : b;
                const int64_t compute = (n + in->arg[D][i]) * in->arg[A][i];
                const int64_t memory = in->arg[W][i] + done * in->arg[K][i];
                const int64_t ticks = compute > memory ? compute : memory;
                out->tick[slot++][i] = ticks;
                elapsed += ticks;
                if (ticks > worst)
                    worst = ticks;
                kv += done;
                done += n;
            }
            lanes *r = out->budget[b];
            r[LINEAR][i] = done;
            r[KV][i] = kv;
            r[TTFT][i] = elapsed;
            r[WORST][i] = worst;
            r[TT_OK][i] = elapsed <= in->arg[TT_CAP][i];
            r[IT_OK][i] = worst <= in->arg[IT_CAP][i];
            r[BOTH][i] = r[TT_OK][i] & r[IT_OK][i];
            any |= r[BOTH][i];
        }
        out->impossible[i] = 1 - any;
    }
}

#ifdef PACKED_ENGINES
#include <immintrin.h>

static int largest_prompt(const batch *in, int first, int count)
{
    int end = 0;
    for (int i = first; i < first + count; ++i)
        if (in->arg[P][i] > end)
            end = (int)in->arg[P][i];
    return end;
}

__attribute__((target("avx2")))
static inline __m256i larger(__m256i a, __m256i b)
{
    return _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
}

__attribute__((target("avx2")))
void avx2(const batch *in, results *out)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi64x(1);
    for (int i = 0; i < LANES; i += 4) {
        const int end = largest_prompt(in, i, 4);
#define GET(f) _mm256_loadu_si256((const __m256i *)&in->arg[f][i])
        const __m256i p = GET(P), d = GET(D), a = GET(A), w = GET(W), k = GET(K);
        const __m256i tc = GET(TT_CAP), ic = GET(IT_CAP);
#undef GET
        __m256i none = one;
        int base = 0;
        for (int b = 1; b <= end; ++b) {
            int slot = base;
            base += 1 + (LIMIT - 1) / b;
            const __m256i size = _mm256_set1_epi64x(b);
            __m256i done = zero, kv = zero, elapsed = zero, worst = zero;
            for (int offset = 0; offset < end; offset += b) {
                const __m256i left = _mm256_sub_epi64(p, done);
                const __m256i active = _mm256_cmpgt_epi64(left, zero);
                const __m256i n = _mm256_blendv_epi8(left, size, _mm256_cmpgt_epi64(left, size));
                const __m256i comp = _mm256_mul_epu32(_mm256_add_epi64(d, n), a);
                const __m256i mem = _mm256_add_epi64(w, _mm256_mul_epu32(done, k));
                const __m256i dt = _mm256_and_si256(active, larger(comp, mem));
                _mm256_storeu_si256((__m256i *)&out->tick[slot++][i], dt);
                elapsed = _mm256_add_epi64(elapsed, dt);
                worst = larger(worst, dt);
                kv = _mm256_add_epi64(kv, _mm256_and_si256(done, active));
                done = _mm256_add_epi64(done, n);
            }
            const __m256i tt_ok = _mm256_andnot_si256(_mm256_cmpgt_epi64(elapsed, tc), one);
            const __m256i it_ok = _mm256_andnot_si256(_mm256_cmpgt_epi64(worst, ic), one);
            const __m256i valid = _mm256_andnot_si256(_mm256_cmpgt_epi64(size, p), tt_ok);
            const __m256i both = _mm256_and_si256(valid, it_ok);
            none = _mm256_andnot_si256(both, none);
#define PUT(f, v) _mm256_storeu_si256((__m256i *)&out->budget[b][f][i], v)
            PUT(LINEAR, done);
            PUT(KV, kv);
            PUT(TTFT, elapsed);
            PUT(WORST, worst);
            PUT(TT_OK, tt_ok);
            PUT(IT_OK, it_ok);
            PUT(BOTH, both);
#undef PUT
        }
        _mm256_storeu_si256((__m256i *)&out->impossible[i], none);
    }
}

__attribute__((target("avx512f")))
void avx512f(const batch *in, results *out)
{
    const int end = largest_prompt(in, 0, LANES);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);
#define GET(f) _mm512_loadu_si512(in->arg[f])
    const __m512i p = GET(P), d = GET(D), a = GET(A), w = GET(W), k = GET(K);
    const __m512i tc = GET(TT_CAP), ic = GET(IT_CAP);
#undef GET
    __mmask8 feasible = 0;
    int base = 0;
    for (int b = 1; b <= end; ++b) {
        int slot = base;
        base += 1 + (LIMIT - 1) / b;
        const __m512i size = _mm512_set1_epi64(b);
        __m512i done = zero, kv = zero, elapsed = zero, worst = zero;
        for (int offset = 0; offset < end; offset += b) {
            const __mmask8 active = _mm512_cmpgt_epi64_mask(p, done);
            const __m512i n = _mm512_min_epi64(size, _mm512_sub_epi64(p, done));
            const __m512i comp = _mm512_mul_epu32(_mm512_add_epi64(d, n), a);
            const __m512i mem = _mm512_add_epi64(w, _mm512_mul_epu32(done, k));
            const __m512i dt = _mm512_maskz_max_epi64(active, comp, mem);
            _mm512_storeu_si512(out->tick[slot++], dt);
            elapsed = _mm512_add_epi64(elapsed, dt);
            worst = _mm512_max_epi64(worst, dt);
            kv = _mm512_mask_add_epi64(kv, active, kv, done);
            done = _mm512_add_epi64(done, n);
        }
        const __mmask8 tt_ok = _mm512_cmple_epi64_mask(elapsed, tc);
        const __mmask8 it_ok = _mm512_cmple_epi64_mask(worst, ic);
        const __mmask8 both = tt_ok & it_ok & _mm512_cmple_epi64_mask(size, p);
        feasible |= both;
#define PUT(f, v) _mm512_storeu_si512(out->budget[b][f], v)
        PUT(LINEAR, done);
        PUT(KV, kv);
        PUT(TTFT, elapsed);
        PUT(WORST, worst);
        PUT(TT_OK, _mm512_maskz_mov_epi64(tt_ok, one));
        PUT(IT_OK, _mm512_maskz_mov_epi64(it_ok, one));
        PUT(BOTH, _mm512_maskz_mov_epi64(both, one));
#undef PUT
    }
    _mm512_storeu_si512(out->impossible, _mm512_maskz_mov_epi64((__mmask8)~feasible, one));
}
#endif
