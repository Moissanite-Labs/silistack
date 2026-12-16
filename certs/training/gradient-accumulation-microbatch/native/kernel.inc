/* Instantiate one pass over independent lanes. MUL takes signed 32-bit
 * operands in 64-bit lanes and produces full-width signed products. */
static TARGET void NAME(const Batch *b, Result *r, int lane)
{
    const V zero = SET(0);
    const V n = SET(b->total);
    const V n2 = MUL(n, n);
    const V m_scale = SET(b->m * SCALE);

    for (; lane + STEP <= b->width; lane += STEP) {
        V sums[MAX_M][DIM], squares[MAX_M][DIM], means[MAX_M][DIM];
        V total[DIM], second[DIM], naive[DIM], weighted[DIM];
        for (int j = 0; j < DIM; ++j) {
            total[j] = second[j] = naive[j] = weighted[j] = zero;
        }

        for (int a = 0; a < b->m; ++a) {
            const V size = SET(b->count[a]);
            const V factor = SET(SCALE / b->count[a]);
            for (int j = 0; j < DIM; ++j) {
                sums[a][j] = squares[a][j] = zero;
            }
            for (int k = 0; k < SLOTS; ++k) {
                const int id = b->index[a][k];
                if (id == IGNORE)
                    continue;
                V s = zero, q = zero, left = zero;
                for (int j = 0; j < DIM; ++j) {
                    const V x = LOAD(&b->x[id][j][lane]);
                    const V xx = MUL(x, x);
                    if (j % 2 == 0) {
                        left = x;
                    } else {
                        const V d = SUB(x, left);
                        STORE(&r->group[id][j / 2][lane], MUL(d, d));
                    }
                    s = ADD(s, x);
                    q = ADD(q, xx);
                    sums[a][j] = ADD(sums[a][j], x);
                    squares[a][j] = ADD(squares[a][j], xx);
                }
                STORE(&r->row[id][lane], SUB(MUL(SET(DIM), q), MUL(s, s)));
                STORE(&r->rms[id][lane], q);
            }
            for (int j = 0; j < DIM; ++j) {
                means[a][j] = MUL(sums[a][j], factor);
                total[j] = ADD(total[j], sums[a][j]);
                second[j] = ADD(second[j], squares[a][j]);
                naive[j] = ADD(naive[j], means[a][j]);
                weighted[j] = ADD(weighted[j], MUL(size, means[a][j]));
            }
        }

        V dot = zero;
        for (int j = 0; j < DIM; ++j) {
            const V s = total[j];
            const V global_var = SUB(MUL(n, second[j]), MUL(s, s));
            STORE(&r->sum[j][lane], s);
            STORE(&r->weighted[j][lane], weighted[j]);
            STORE(&r->bias[j][lane], SUB(MUL(n, naive[j]), MUL(m_scale, s)));
            dot = ADD(dot, MUL(naive[j], s));

            V pairs = zero;
            for (int a = 0; a < b->m; ++a) {
                const V count = SET(b->count[a]);
                const V local_var = SUB(MUL(count, squares[a][j]),
                                        MUL(sums[a][j], sums[a][j]));
                const V delta = SUB(MUL(n2, local_var), MUL(MUL(count, count), global_var));
                STORE(&r->delta[a][j][lane], delta);
                for (int c = a + 1; c < b->m; ++c) {
                    const V distance = SET(b->count[c] - b->count[a]);
                    pairs = ADD(pairs, MUL(distance, SUB(means[a][j], means[c][j])));
                }
            }
            STORE(&r->pairs[j][lane], pairs);
        }
        STORE(&r->dot[lane], dot);
        STORE(&r->reversed[lane], NEGATIVE(dot));
    }
#if STEP > 1
    if (lane < b->width)
        scalar(b, r, lane);
#endif
}
#undef NAME
#undef STEP
#undef TARGET
#undef V
#undef SET
#undef LOAD
#undef STORE
#undef ADD
#undef SUB
#undef MUL
#undef NEGATIVE
