/* Instantiate the same lane-wise integer algebra at two register widths. */
#if WIDTH == 4
#define TARGET __attribute__((target("avx2")))
#define GRAM gram4
#define ENCODE encode4
#define V __m256i
#define SET _mm256_set1_epi64x
#define LOAD(p) _mm256_loadu_si256((const __m256i_u *)(p))
#define STORE(p, x) _mm256_storeu_si256((__m256i_u *)(p), (x))
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define MUL _mm256_mul_epi32
#define GT _mm256_cmpgt_epi64
#define EQ _mm256_cmpeq_epi64
#define SELECT(cond, yes, no) _mm256_blendv_epi8((no), (yes), (cond))
#elif WIDTH == 8
#define TARGET __attribute__((target("avx512f")))
#define GRAM gram8
#define ENCODE encode8
#define V __m512i
#define SET _mm512_set1_epi64
#define LOAD _mm512_loadu_si512
#define STORE _mm512_storeu_si512
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define MUL _mm512_mul_epi32
#define GT _mm512_cmpgt_epi64_mask
#define EQ _mm512_cmpeq_epi64_mask
#define SELECT(cond, yes, no) _mm512_mask_blend_epi64((cond), (no), (yes))
#else
#error unsupported width
#endif

static TARGET void GRAM(const Batch *a, Bounds *b)
{
    int d = a->d, m = a->m;
    const V zero = SET(0), one = SET(1), twice_d = SET(2 * d);
    for (int l = 0; l < LANES; l += WIDTH) {
        V sum = zero, peak = zero;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= i; ++j) {
                V dot = zero;
                for (int r = 0; r < d; ++r)
                    dot = ADD(dot, MUL(LOAD(a->w[i][r] + l), LOAD(a->w[j][r] + l)));
                STORE(b->gram[i][j] + l, dot);
                if (i != j) {
                    STORE(b->gram[j][i] + l, dot);
                    sum = ADD(sum, MUL(twice_d, MUL(dot, dot)));
                    V mag = SELECT(GT(zero, dot), SUB(zero, dot), dot);
                    peak = SELECT(GT(mag, peak), mag, peak);
                }
            }
        }
        V c = LOAD(a->c + l), c2 = MUL(c, c);
        V slack = SUB(sum, MUL(SET(m * (m - d)), c2));
        V lhs = MUL(SET(d * (m - 1)), MUL(peak, peak));
        V rhs = MUL(SET(m - d), c2);
        V ok = SELECT(GT(rhs, lhs), zero, one);
        STORE(b->slack + l, slack);
        STORE(b->peak + l, peak);
        STORE(b->welch + l, SELECT(GT(zero, slack), zero, ok));
    }
}

static TARGET void ENCODE(const Batch *a, Encoding *e)
{
    const V zero = SET(0), one = SET(1);
    for (int l = 0; l < LANES; l += WIDTH) {
        V y[MAX_D], c = LOAD(a->c + l), lam = LOAD(a->lam + l);
        V bound = MUL(c, lam), tau = LOAD(a->tau + l);
        for (int i = 0; i < a->m; ++i) {
            V p = SUB(MUL(c, LOAD(a->z[i] + l)), lam);
            STORE(e->p[i] + l, SELECT(GT(p, zero), p, zero));
        }
        for (int r = 0; r < a->d; ++r) {
            V x = zero, fit = zero;
            for (int i = 0; i < a->m; ++i) {
                V w = LOAD(a->w[i][r] + l);
                x = ADD(x, MUL(w, LOAD(a->z[i] + l)));
                fit = ADD(fit, MUL(w, LOAD(e->p[i] + l)));
            }
            STORE(e->x[r] + l, x);
            y[r] = SUB(MUL(c, x), fit);
        }
        V support = one, kkt = one;
        for (int i = 0; i < a->m; ++i) {
            V corr = zero, dual = zero;
            for (int r = 0; r < a->d; ++r) {
                V w = LOAD(a->w[i][r] + l);
                corr = ADD(corr, MUL(w, LOAD(e->x[r] + l)));
                dual = ADD(dual, MUL(w, y[r]));
            }
            V jump = SELECT(GT(corr, tau), one, zero);
            STORE(e->corr[i] + l, corr);
            STORE(e->jump[i] + l, jump);
            STORE(e->dual[i] + l, dual);
            V actual = SELECT(GT(LOAD(a->z[i] + l), zero), one, zero);
            support = SELECT(EQ(actual, jump), support, zero);
            V mag = SELECT(GT(zero, dual), SUB(zero, dual), dual);
            V inactive = SELECT(GT(mag, bound), zero, kkt);
            V active = SELECT(EQ(dual, bound), kkt, zero);
            kkt = SELECT(GT(LOAD(e->p[i] + l), zero), active, inactive);
        }
        STORE(e->recovered + l, support);
        STORE(e->kkt + l, kkt);
    }
}

#undef TARGET
#undef GRAM
#undef ENCODE
#undef V
#undef SET
#undef LOAD
#undef STORE
#undef ADD
#undef SUB
#undef MUL
#undef GT
#undef EQ
#undef SELECT
