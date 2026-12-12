#include "internal.h"
#include <immintrin.h>

static inline __m256i load8(const uint32_t *p)
{
    return _mm256_loadu_si256((const __m256i_u *)p);
}

static inline void store8(uint32_t *p, __m256i v)
{
    _mm256_storeu_si256((__m256i_u *)p, v);
}

/* Test the high half so that states with bit 31 set compare correctly. */
static inline __m256i needs_digit(__m256i x)
{
    return _mm256_cmpeq_epi32(_mm256_srli_epi32(x, 16), _mm256_setzero_si256());
}

int decode_avx2(Rans *r, size_t rounds, uint32_t *out)
{
    if (!valid_input(r, rounds))
        return 0;
    uint32_t packed[256];
    const uint32_t *table = compact_slots(r, packed);
    const __m256i mask = _mm256_set1_epi32((1 << r->m) - 1);
    const __m256i digit_max = _mm256_set1_epi32((1 << r->bits) - 1);
    const __m256i symbol_mask = _mm256_set1_epi32(65535);
    const __m256i one = _mm256_set1_epi32(1);
    const __m128i m = _mm_cvtsi32_si128((int)r->m);
    const __m128i bits = _mm_cvtsi32_si128((int)r->bits);
    __m256i states[2] = {load8(r->x), load8(r->x + 8)};
    __m256i positions[2] = {load8(r->pos), load8(r->pos + 8)};
    const __m256i ends[2] = {load8(r->end), load8(r->end + 8)};
    for (size_t row = 0; row < rounds; ++row) {
        __m256i need[2];
        for (size_t half = 0; half < 2; ++half) {
            const __m256i x = states[half];
            const __m256i j = _mm256_and_si256(x, mask);
            const __m256i slot = _mm256_i32gather_epi32((const int *)table, j, 4);
            __m256i rem, f;
            if (r->m <= 8) {
                rem = _mm256_and_si256(_mm256_srli_epi32(slot, 16), _mm256_set1_epi32(255));
                f = _mm256_add_epi32(_mm256_srli_epi32(slot, 24), one);
            } else {
                rem = _mm256_i32gather_epi32((const int *)r->residues, j, 4);
                f = _mm256_add_epi32(_mm256_srli_epi32(slot, 16), one);
            }
            store8(out + row * LANES + 8 * half, _mm256_and_si256(slot, symbol_mask));
            states[half] = _mm256_add_epi32(_mm256_mullo_epi32(f, _mm256_srl_epi32(x, m)), rem);
            need[half] = needs_digit(states[half]);
        }

        /* The halves share only the loop exit test. Masked-off lanes
         * read no digits. Subtracting an all-ones mask increments pos. */
        for (;;) {
            const __m256i any = _mm256_or_si256(need[0], need[1]);
            if (_mm256_testz_si256(any, any))
                break;
            for (size_t half = 0; half < 2; ++half) {
                const __m256i pos = positions[half];
                const __m256i x = states[half];
                if (!_mm256_testz_si256(need[half], _mm256_cmpeq_epi32(pos, ends[half])))
                    return 0;
                const __m256i d = _mm256_mask_i32gather_epi32(
                    _mm256_setzero_si256(), (const int *)r->digits, pos, need[half], 4);
                /* No digit may set any bit outside the radix mask. */
                if (!_mm256_testc_si256(digit_max, d))
                    return 0;
                const __m256i refill = _mm256_or_si256(_mm256_sll_epi32(x, bits), d);
                states[half] = _mm256_blendv_epi8(x, refill, need[half]);
                positions[half] = _mm256_sub_epi32(pos, need[half]);
                need[half] = needs_digit(states[half]);
            }
        }
    }
    for (size_t half = 0; half < 2; ++half) {
        store8(r->x + half * 8, states[half]);
        store8(r->pos + half * 8, positions[half]);
    }
    return 1;
}

void encode_avx2(unsigned m, const uint32_t *x, const uint32_t *f,
                 const uint32_t *c, uint32_t *out)
{
    for (size_t i = 0; i < LANES; i += 8) {
        __m256i q = load8(x + i);
        __m256i rem = _mm256_setzero_si256();
        const __m256i divisor = load8(f + i);
        const __m256i limit = _mm256_sub_epi32(divisor, _mm256_set1_epi32(1));
        /* Restoring division. Since the trial remainder is < 2f <= 131072,
         * signed comparisons are exact even for a full-width dividend. */
        for (unsigned bit = 0; bit < 32; ++bit) {
            rem = _mm256_or_si256(_mm256_slli_epi32(rem, 1), _mm256_srli_epi32(q, 31));
            q = _mm256_slli_epi32(q, 1);
            const __m256i take = _mm256_cmpgt_epi32(rem, limit);
            rem = _mm256_sub_epi32(rem, _mm256_and_si256(divisor, take));
            q = _mm256_sub_epi32(q, take);
        }
        const __m256i base = _mm256_sll_epi32(q, _mm_cvtsi32_si128((int)m));
        store8(out + i, _mm256_add_epi32(base, _mm256_add_epi32(load8(c + i), rem)));
    }
}
