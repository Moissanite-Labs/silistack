/* Included once per vector width. No global instruction-set flags required. */
#if LANES == 4
#define TARGET __attribute__((target("avx2")))
#define GAUGE gauge_avx2
#define QUANT quant_avx2
#define V __m256i
#define LOAD(p) _mm256_loadu_si256((const void *)(p))
#define STORE(p,x) _mm256_storeu_si256((void *)(p), (x))
#define SPLAT(x) _mm256_set1_epi64x(x)
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define XOR _mm256_xor_si256
#define MUL _mm256_mul_epi32
#define MAX _mm256_max_epi32
#define SHR _mm256_srli_epi64
#define SIGN(x) _mm256_cmpgt_epi64(SPLAT(0), (x))
#define ZERO_MASK(x) _mm256_cmpeq_epi64((x), SPLAT(0))
#else
#define TARGET __attribute__((target("avx512f")))
#define GAUGE gauge_avx512f
#define QUANT quant_avx512f
#define V __m512i
#define LOAD(p) _mm512_loadu_si512(p)
#define STORE(p,x) _mm512_storeu_si512((p), (x))
#define SPLAT(x) _mm512_set1_epi64(x)
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define XOR _mm512_xor_si512
#define MUL _mm512_mul_epi32
#define MAX _mm512_max_epi32
#define SHR _mm512_srli_epi64
#define SIGN(x) _mm512_srai_epi64((x), 63)
#define ZERO_MASK(x) _mm512_maskz_set1_epi64(_mm512_cmpeq_epi64_mask((x), SPLAT(0)), -1)
#endif

/* MAX sees only nonnegative magnitudes below 2^31, with high halves zero. */
#define APPLY_SIGN(x,m) SUB(XOR((x), (m)), (m))
#define ABS(x) APPLY_SIGN((x), SIGN(x))

TARGET static void GAUGE(const GaugeInput *in, Gauge *out, size_t n)
{
    size_t i = 0;
    for (; i + LANES <= n; i += LANES) {
        V raw[4] = {SPLAT(0)}, scaled[4] = {SPLAT(0)};
        for (size_t j = 0; j < D; ++j) {
            const Channel *c = &in->data[j];
            V left = LOAD(&in->left[j][i]), right = LOAD(&in->right[j][i]);
            V x[2], w[2], tx[2], tw[2];
            for (size_t r = 0; r < 2; ++r) {
                x[r] = LOAD(&c->x[r][i]);
                w[r] = LOAD(&c->w[r][i]);
                tx[r] = MUL(x[r], left);
                tw[r] = MUL(w[r], right);
            }
            for (size_t r = 0; r < 2; ++r) {
                for (size_t k = 0; k < 2; ++k) {
                    size_t b = 2*r+k;
                    raw[b] = ADD(raw[b], MUL(x[r], w[k]));
                    scaled[b] = ADD(scaled[b], MUL(tx[r], tw[k]));
                }
            }
            V a = MAX(ABS(x[0]), ABS(x[1])), b = MAX(ABS(w[0]), ABS(w[1]));
            V u = MAX(ABS(tx[0]), ABS(tx[1])), v = MAX(ABS(tw[0]), ABS(tw[1]));
            STORE(&out->product[j][i], MUL(a, b));
            STORE(&out->moved[j][i], MUL(u, v));
            STORE(&out->worst[j][i], MAX(u, v));
        }
        for (size_t k = 0; k < 4; ++k) {
            STORE(&out->dot[k][i], raw[k]);
            STORE(&out->migrated[k][i], scaled[k]);
        }
    }
    gauge_range(in, out, i, n);
}

/* The outlier's scale cancels its peak change. Ordinary X peaks have
 * exponents 12,8,4 and W peaks 4,8,12 in the fixed-point input units. */
#define CODE(num,sign,bits) APPLY_SIGN(SHR(ADD((num), SPLAT(1 << ((bits)-1))), bits), (sign))

TARGET static void QUANT(const Channel *in, Errors *out, size_t n)
{
    size_t i = 0;
    for (; i + LANES <= n; i += LANES) {
        V exact[4] = {SPLAT(0)}, q[3][4] = {{SPLAT(0)}};
        V lost_x[3] = {SPLAT(0)}, lost_w[3] = {SPLAT(0)};
        for (size_t j = 0; j < D; ++j) {
            V x[2], w[2], qx[3][2], qw[3][2];
            for (size_t r = 0; r < 2; ++r) {
                x[r] = LOAD(&in[j].x[r][i]);
                w[r] = LOAD(&in[j].w[r][i]);
                V sx = SIGN(x[r]), sw = SIGN(w[r]);
                V nx = MUL(APPLY_SIGN(x[r], sx), SPLAT(LEVELS));
                V nw = MUL(APPLY_SIGN(w[r], sw), SPLAT(LEVELS));
                qx[0][r] = CODE(nx, sx, 12);
                qw[0][r] = CODE(nw, sw, 4);
                qx[1][r] = j ? CODE(nx, sx, 8) : qx[0][r];
                qw[1][r] = j ? CODE(nw, sw, 8) : qw[0][r];
                qx[2][r] = j ? CODE(nx, sx, 4) : qx[0][r];
                qw[2][r] = j ? CODE(nw, sw, 12) : qw[0][r];
            }
            for (size_t r = 0; r < 2; ++r)
                for (size_t k = 0; k < 2; ++k)
                    exact[2*r+k] = ADD(exact[2*r+k], MUL(x[r], w[k]));
            for (size_t h = 0; h < 3; ++h) {
                for (size_t r = 0; r < 2; ++r) {
                    if (j) {
                        lost_x[h] = SUB(lost_x[h], ZERO_MASK(qx[h][r]));
                        lost_w[h] = SUB(lost_w[h], ZERO_MASK(qw[h][r]));
                    }
                    for (size_t k = 0; k < 2; ++k) {
                        size_t b = 2*r+k;
                        q[h][b] = ADD(q[h][b], MUL(qx[h][r], qw[h][k]));
                    }
                }
            }
        }
        for (size_t h = 0; h < 3; ++h) {
            Quantized *z = &out->at[h];
            STORE(&z->lost_x[i], lost_x[h]);
            STORE(&z->lost_w[i], lost_w[h]);
            for (size_t k = 0; k < 4; ++k) {
                V diff = SUB(MUL(q[h][k], SPLAT(PEAK)), MUL(exact[k], SPLAT(LEVELS*LEVELS)));
                STORE(&z->dot[k][i], q[h][k]);
                STORE(&z->squared[k][i], MUL(diff, diff));
            }
        }
    }
    quant_range(in, out, i, n);
}

#undef TARGET
#undef GAUGE
#undef QUANT
#undef V
#undef LOAD
#undef STORE
#undef SPLAT
#undef ADD
#undef SUB
#undef XOR
#undef MUL
#undef MAX
#undef SHR
#undef SIGN
#undef ZERO_MASK
#undef APPLY_SIGN
#undef ABS
#undef CODE
