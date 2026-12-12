/* Included once per arithmetic backend. Each lane holds one signed 64-bit
 * result. Both factors of MUL fit in signed 32 bits by construction. */
ATTR static void FN(shared)(int first)
{
    int t = first;
    for (; t + LANES <= tokens; t += LANES) {
        for (int m = 0; m < BATCH; ++m) {
            V accum[HEADS] = {0};
            for (int j = 0; j < dim; ++j) {
                const V k = LOAD(&keys[m][j][t]);
                for (int h = 0; h < heads; ++h) {
                    const V q = SET(queries[m][h][j]);
                    accum[h] = ADD(accum[h], MUL(q, k));
                }
            }
            for (int h = 0; h < heads; ++h)
                STORE(&got.shared[m][h][t], accum[h]);
        }
    }
#if LANES > 1
    if (t < tokens)
        scalar_shared(t);
#endif
}

ATTR static void FN(replicated)(int first)
{
    const int end = tokens - (tokens - first) % LANES;
    for (int m = 0; m < BATCH; ++m)
        for (int h = 0; h < heads; ++h)
            for (int t = first; t < end; t += LANES) {
                V accum = SET(0);
                for (int j = 0; j < dim; ++j) {
                    const V k = LOAD(&copies[m][h][j][t]);
                    const V q = SET(queries[m][h][j]);
                    accum = ADD(accum, MUL(q, k));
                }
                STORE(&got.replicated[m][h][t], accum);
            }
#if LANES > 1
    if (end < tokens)
        scalar_replicated(end);
#endif
}

ATTR static void FN(roof)(int first)
{
    int i = first;
    for (; i + LANES <= rows; i += LANES) {
        const V volume = MUL(MUL(LOAD(&batch_size[i]), LOAD(&context[i])),
                             LOAD(&width[i]));
        const V work = MUL(SET(4), LOAD(&query_count[i]));
        const V traffic = MUL(MUL(SET(2), LOAD(&groups[i])), LOAD(&bytes_per[i]));
        const V num = MUL(SET(2), LOAD(&sharing[i]));
        const V den = LOAD(&bytes_per[i]);
        /* Factor out volume before cross multiplication. */
        const V ridge = SUB(MUL(work, LOAD(&peak_den[i])),
                            MUL(traffic, LOAD(&peak_num[i])));
        STORE(&got.flops[i], MUL(volume, work));
        STORE(&got.bytes[i], MUL(volume, traffic));
        STORE(&got.ai_num[i], num);
        STORE(&got.ai_den[i], den);
        STORE(&got.ridge[i], MUL(volume, ridge));
    }
#if LANES > 1
    if (i < rows)
        scalar_roof(i);
#endif
}

ATTR static void FN(centroid)(int first)
{
    const V g = SET(heads);
    int i = first;
    for (; i + LANES <= rows; i += LANES) {
        V loss = SET(0), minimum = SET(0), gap = SET(0);
        for (int j = 0; j < ENTRIES; ++j) {
            const V y = LOAD(&candidate[j][i]);
            V sum = SET(0), square = SET(0), error = SET(0);
            for (int h = 0; h < heads; ++h) {
                const V x = LOAD(&matrix[h][j][i]);
                const V diff = SUB(x, y);
                sum = ADD(sum, x);
                square = ADD(square, MUL(x, x));
                error = ADD(error, MUL(diff, diff));
            }
            const V bias = SUB(sum, MUL(g, y));
            loss = ADD(loss, MUL(g, error));
            minimum = ADD(minimum, SUB(MUL(g, square), MUL(sum, sum)));
            gap = ADD(gap, MUL(bias, bias));
        }
        STORE(&got.loss[i], loss);
        STORE(&got.minimum[i], minimum);
        STORE(&got.gap[i], gap);
    }
#if LANES > 1
    if (i < rows)
        scalar_centroid(i);
#endif
}

#undef LANES
#undef ATTR
#undef V
#undef FN
#undef LOAD
#undef STORE
#undef ADD
#undef SUB
#undef SET
#undef MUL
