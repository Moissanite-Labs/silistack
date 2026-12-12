/* Included once per instruction set. Each lane is an independent problem. */
#define READ(field) LOAD(&in.field[offset])
#define WRITE(field, x) STORE(&out.field[offset], (x))
#define DOT(x, y) ADD(MUL((x)[0], (y)[0]), MUL((x)[1], (y)[1]))

static TARGET void KERNEL(int count, int first)
{
    int offset = first;
    for (; offset + LANES <= CASES; offset += LANES) {
        /* Spectral data for beta = numerator / 8. Check the full Gram
           residual as well as classifying the eigenvalue along k. */
        V b = READ(numerator), k[4], h[4][4], norm = NUM(0);
        for (int a = 0; a < 4; ++a) {
            k[a] = READ(direction[a]);
            norm = ADD(norm, MUL(k[a], k[a]));
        }
        V eig = SUB(NUM(8), MUL(b, norm));
        WRITE(eigenvalue, eig);
        WRITE(stable, MUL(GT(eig, NUM(-9)), GT(NUM(9), eig)));
        WRITE(reflection, EQ(eig, NUM(-8)));
        for (int a = 0; a < 4; ++a)
            for (int d = 0; d < 4; ++d)
                h[a][d] = SUB(NUM(a == d ? 8 : 0), MUL(b, MUL(k[a], k[d])));
        for (int a = 0; a < 4; ++a)
            for (int d = 0; d < 4; ++d) {
                V gram = NUM(a == d ? -64 : 0);
                for (int r = 0; r < 4; ++r)
                    gram = ADD(gram, MUL(h[r][a], h[r][d]));
                WRITE(gram_error[a][d], gram);
            }

        /* Two value coordinates. Scale the state by another factor of 4
           at each write to avoid division, including the overwrite. */
        for (int a = 0; a < 2; ++a) {
            V row[4] = {NUM(0), NUM(0), NUM(0), NUM(0)};
            for (int i = 0; i < 5; ++i) {
                V increment = MUL(NUM(1 << (2 * i)), READ(memory_value[i][a]));
                for (int d = 0; d < 4; ++d)
                    increment = SUB(increment, MUL(row[d], READ(memory_key[i % 4][d])));
                for (int d = 0; d < 4; ++d)
                    row[d] = ADD(MUL(NUM(4), row[d]),
                                 MUL(increment, READ(memory_key[i % 4][d])));
                if (i < 3)
                    continue;
                for (int r = 0; r < 4; ++r) {
                    V recall = NUM(0);
                    for (int d = 0; d < 4; ++d)
                        recall = ADD(recall, MUL(row[d], READ(memory_key[r][d])));
                    int latest = i == 4 && r == 0 ? 4 : r;
                    V desired = MUL(NUM(1 << (2 * i + 2)), READ(memory_value[latest][a]));
                    WRITE(recalled[i - 3][r][a], recall);
                    WRITE(recall_error[i - 3][r][a], SUB(recall, desired));
                }
            }
        }

        /* For D_ii = 2^i (one-based), E = D L D^-1, B = 4 D T D^-1.
           Check the entire (I+E) B, including entries above the diagonal. */
        V u[MAX_C][2], factors[MAX_C][MAX_C], prefix[MAX_C];
        V scaled_t[MAX_C][MAX_C], gates[MAX_C], steps[MAX_C];
        V initial[2][2], seq[2][2], delta[MAX_C][2];
        V product = NUM(1);
        for (int i = 0; i < count; ++i) {
            gates[i] = READ(gate[i]);
            steps[i] = READ(step[i]);
            product = MUL(product, gates[i]);
            prefix[i] = product;
            for (int a = 0; a < 2; ++a)
                u[i][a] = READ(key[i][a]);
            for (int j = 0; j < count; ++j)
                scaled_t[i][j] = READ(triangular[i][j]);
        }
        for (int i = 0; i < count; ++i) {
            V lower[MAX_C] = {0};
            factors[i][i] = NUM(1);
            for (int j = 0; j < i; ++j) {
                factors[i][j] = MUL(factors[i - 1][j], gates[i]);
                lower[j] = MUL(MUL(steps[i], factors[i][j]), DOT(u[i], u[j]));
            }
            for (int j = 0; j < count; ++j) {
                V residual = scaled_t[i][j];
                for (int r = 0; r < i; ++r)
                    residual = ADD(residual, MUL(lower[r], scaled_t[r][j]));
                if (i == j)
                    residual = SUB(residual, steps[i]);
                WRITE(tri_error[i][j], residual);
            }
        }

        for (int a = 0; a < 2; ++a)
            for (int d = 0; d < 2; ++d)
                seq[a][d] = initial[a][d] = READ(start[a][d]);

        for (int i = 0; i < count; ++i) {
            /* D_i times the pseudo-value and corrected key in the reduced
               variables (u, x, b), then form R = U - W S_0^T. */
            V pseudo[2] = {NUM(0), NUM(0)}, corrected[2] = {NUM(0), NUM(0)};
            V q[2] = {READ(query[i][0]), READ(query[i][1])};
            for (int j = 0; j <= i; ++j) {
                V scaled = MUL(scaled_t[i][j], NUM(2 << j));
                V weighted = MUL(scaled_t[i][j], prefix[j]);
                for (int d = 0; d < 2; ++d) {
                    pseudo[d] = ADD(pseudo[d], MUL(scaled, READ(value[j][d])));
                    corrected[d] = ADD(corrected[d], MUL(weighted, u[j][d]));
                }
            }
            for (int a = 0; a < 2; ++a) {
                delta[i][a] = SUB(pseudo[a], DOT(initial[a], corrected));
                V update = MUL(steps[i], SUB(MUL(NUM(2 << i), READ(value[i][a])),
                                              MUL(gates[i], DOT(seq[a], u[i]))));
                for (int d = 0; d < 2; ++d)
                    seq[a][d] = ADD(MUL(gates[i], seq[a][d]), MUL(update, u[i][d]));

                /* All WY prefixes use the original state, never the previous
                   reconstructed state. Compare states AND readouts. */
                V block[2];
                for (int d = 0; d < 2; ++d) {
                    block[d] = MUL(prefix[i], initial[a][d]);
                    for (int j = 0; j <= i; ++j)
                        block[d] = ADD(block[d], MUL(factors[i][j],
                                                     MUL(delta[j][a], u[j][d])));
                    WRITE(sequential[i][a][d], seq[a][d]);
                    WRITE(chunk[i][a][d], block[d]);
                }
                WRITE(seq_read[i][a], DOT(seq[a], q));
                WRITE(wy_read[i][a], DOT(block, q));
            }
        }
    }
#if LANES > 1
    if (offset < CASES)
        scalar(count, offset);
#endif
}

#undef READ
#undef WRITE
#undef DOT
#undef TARGET
#undef KERNEL
#undef V
#undef LANES
#undef NUM
#undef LOAD
#undef STORE
#undef ADD
#undef SUB
#undef MUL
#undef EQ
#undef GT
