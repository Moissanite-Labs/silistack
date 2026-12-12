/* Operations on WIDTH independent 32-bit lanes. Compile once per ISA so
   dispatch and the scalar tail never require a vector instruction set. */
#include <string.h>

#if WIDTH == 16
#include <immintrin.h>
typedef __m512i I;
typedef __m512 F;
#define MATCH match_avx512
#define SCORE score_avx512
#define load(a) _mm512_loadu_si512(a)
#define store(a,b) _mm512_storeu_si512(a,b)
#define constant _mm512_set1_epi32
#define add _mm512_add_epi32
#define sub _mm512_sub_epi32
#define mul _mm512_mullo_epi32
#define either _mm512_or_si512
#define both _mm512_and_si512
#define diff _mm512_xor_si512
#define shift _mm512_srli_epi32
#define gt _mm512_cmpgt_epi32_mask
#define eq _mm512_cmpeq_epi32_mask
#define pick(mask,t,f) _mm512_mask_blend_epi32(mask,f,t)
#define convert _mm512_cvtepi32_ps
#define bits _mm512_castps_si512
#define real _mm512_castsi512_ps
#define product _mm512_mul_ps
#define sum _mm512_add_ps
#define quotient _mm512_div_ps

#elif WIDTH == 8
#include <immintrin.h>
typedef __m256i I;
typedef __m256 F;
#define MATCH match_avx2
#define SCORE score_avx2
#define load(a) _mm256_loadu_si256((const __m256i_u *)(a))
#define store(a,b) _mm256_storeu_si256((__m256i_u *)(a),b)
#define constant _mm256_set1_epi32
#define add _mm256_add_epi32
#define sub _mm256_sub_epi32
#define mul _mm256_mullo_epi32
#define either _mm256_or_si256
#define both _mm256_and_si256
#define diff _mm256_xor_si256
#define shift _mm256_srli_epi32
#define gt _mm256_cmpgt_epi32
#define eq _mm256_cmpeq_epi32
#define pick(mask,t,f) _mm256_blendv_epi8(f,t,mask)
#define convert _mm256_cvtepi32_ps
#define bits _mm256_castps_si256
#define real _mm256_castsi256_ps
#define product _mm256_mul_ps
#define sum _mm256_add_ps
#define quotient _mm256_div_ps

#elif WIDTH == 1
typedef uint32_t I;
typedef float F;
#define MATCH match_scalar
#define SCORE score_scalar
#define load(a) (*(a))
#define store(a,b) (*(a)=(b))
#define constant(x) ((I)(x))
#define add(a,b) ((a)+(b))
#define sub(a,b) ((a)-(b))
#define mul(a,b) ((a)*(b))
#define either(a,b) ((a)|(b))
#define both(a,b) ((a)&(b))
#define diff(a,b) ((a)^(b))
#define shift(a,b) ((a)>>(b))
#define gt(a,b) ((a)>(b))
#define eq(a,b) ((a)==(b))
#define pick(mask,t,f) ((mask)?(t):(f))
#define convert(x) ((F)(x))
#define product mul
#define sum add
#define quotient(a,b) ((a)/(b))
static inline I bits(F value)
{
    I x;
    memcpy(&x, &value, sizeof x);
    return x;
}
static inline F real(I x)
{
    F value;
    memcpy(&value, &x, sizeof value);
    return value;
}
#else
#error "WIDTH must be 1, 8 or 16"
#endif
