/* Instantiate once per lane type. Each lane holds an independent example.
 * All multiplies have signed 32-bit factors and produce signed 64-bit results.
 * See the bounds at valid_input(). */
static TARGET void PROJECT(const Inputs *in, Results *out, size_t start, size_t end)
{
    for (size_t b = start; b < end; b += WIDTH) {
        V p[M][R];
        for (int i = 0; i < M; ++i)
            for (int a = 0; a < R; ++a)
                p[i][a] = READ(in->p[i][a] + b);
        V h = READ(in->h + b);
        V d = MUL(h, h);
        V total = CONST(0), kept = CONST(0), discarded = CONST(0);
        for (int j = 0; j < N; ++j) {
            V g[M], reduced[R];
            for (int i = 0; i < M; ++i) {
                g[i] = READ(in->g[T-1][i][j] + b);
                total = ADD(total, MUL(g[i], g[i]));
            }
            for (int a = 0; a < R; ++a) {
                V z = CONST(0);
                for (int i = 0; i < M; ++i)
                    z = ADD(z, MUL(p[i][a], g[i]));
                reduced[a] = z;
                kept = ADD(kept, MUL(z, z));
                WRITE(out->v[COMPRESSED + a*N + j] + b, z);
            }
            for (int i = 0; i < M; ++i) {
                V z = CONST(0);
                for (int a = 0; a < R; ++a)
                    z = ADD(z, MUL(p[i][a], reduced[a]));
                WRITE(out->v[LIFTED + i*N + j] + b, z);
                V residual = SUB(MUL(d, g[i]), z);
                discarded = ADD(discarded, MUL(residual, residual));
            }
        }
        WRITE(out->v[ENERGY_G] + b, total);
        WRITE(out->v[ENERGY_R] + b, kept);
        WRITE(out->v[ENERGY_ERROR] + b, discarded);
        WRITE(out->v[LHS] + b, MUL(total, MUL(d, d)));
        WRITE(out->v[RHS] + b, ADD(MUL(kept, d), discarded));
    }
}

static TARGET void OPTIMIZE(const Inputs *in, Results *out, size_t start, size_t end)
{
    for (size_t b = start; b < end; b += WIDTH) {
        V m = READ(in->m + b), n = READ(in->n + b), r = READ(in->r + b);
        V small = MINIMUM(m, n), large = SUB(ADD(m, n), small);
        V full_slots = MUL(ADD(m, m), n);
        V projected_slots = MUL(r, ADD(small, ADD(large, large)));
        WRITE(out->v[FULL_SLOTS] + b, full_slots);
        WRITE(out->v[PROJECTED_SLOTS] + b, projected_slots);
        WRITE(out->v[SAVINGS] + b, SUB(full_slots, projected_slots));

        V h = READ(in->h + b), p[M][R];
        for (int i = 0; i < M; ++i)
            for (int a = 0; a < R; ++a)
                p[i][a] = READ(in->p[i][a] + b);

        for (int j = 0; j < N; ++j) {
            V full[M], reduced[R], coord[R];
            for (int i = 0; i < M; ++i)
                full[i] = CONST(0);
            for (int a = 0; a < R; ++a)
                reduced[a] = CONST(0);

            /* beta = 2/3. Multiply each recurrence by 3^(t+1)
             * and the projected coordinates by a further factor h. */
            int scale = 1;
            for (int t = 0; t < T; ++t) {
                V g[M];
                for (int i = 0; i < M; ++i) {
                    g[i] = READ(in->g[t][i][j] + b);
                    full[i] = ADD(ADD(full[i], full[i]), MUL(CONST(scale), g[i]));
                }
                for (int a = 0; a < R; ++a) {
                    V z = CONST(0);
                    for (int i = 0; i < M; ++i)
                        z = ADD(z, MUL(p[i][a], g[i]));
                    coord[a] = z;
                    reduced[a] = ADD(ADD(reduced[a], reduced[a]), MUL(CONST(scale), z));
                }
                scale *= 3;
            }
            for (int i = 0; i < M; ++i)
                WRITE(out->v[FULL_EMA + i*N + j] + b, full[i]);
            for (int a = 0; a < R; ++a)
                WRITE(out->v[EMA + a*N + j] + b, reduced[a]);

            for (int i = 0; i < M; ++i) {
                V lift = CONST(0), moment = CONST(0), square = CONST(0);
                for (int a = 0; a < R; ++a) {
                    lift = ADD(lift, MUL(p[i][a], coord[a]));
                    moment = ADD(moment, MUL(p[i][a], reduced[a]));
                    square = ADD(square, MUL(p[i][a], MUL(coord[a], coord[a])));
                }
                WRITE(out->v[LIFTED_EMA + i*N + j] + b, moment);
                /* Unit basis p/h, common denominator h^4. */
                V defect = SUB(MUL(h, square), MUL(lift, lift));
                WRITE(out->v[DEFECT + i*N + j] + b, defect);
            }
        }
    }
}

#undef TARGET
#undef PROJECT
#undef OPTIMIZE
#undef WIDTH
#undef V
#undef CONST
#undef READ
#undef WRITE
#undef ADD
#undef SUB
#undef MUL
#undef MINIMUM
