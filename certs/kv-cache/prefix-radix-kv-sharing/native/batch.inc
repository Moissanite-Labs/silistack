/* One stream per lane. This file is instantiated for 1, 4 and 8 lanes.
   All comparisons produce an all-ones mask for true, including scalar. */
#define READ(dst, row) memcpy(&(dst), &(row)[lane], sizeof(Word))
#define WRITE(row, src) memcpy(&(row)[lane], &(src), sizeof(Word))
#define PICK(mask, a, b) (((mask) & (a)) | (~(mask) & (b)))

TARGET static void PREFILL(const Tokens *in, States *out)
{
    /* |h'| <= 97 |h|_max + 32 for at most 32 tokens.
       Three layers from |h| <= 64 stay below 60 million. */
    for (int lane = 0; lane < LANES; lane += WIDTH) {
        Word state[LENGTH];
        for (int i = 0; i < in->n; ++i)
            READ(state[i], in->x[i]);
        for (int l = 0; l < LAYERS; ++l) {
            Word sum = {0};
            for (int i = 0; i < in->n; ++i) {
                Word h = state[i];
                Word k = h + h + i;
                Word v = h + h + h - 1;
                sum += v;
                state[i] = h + sum;
                WRITE(out->key[l][i], k);
                WRITE(out->value[l][i], v);
                WRITE(out->hidden[l][i], state[i]);
            }
        }
    }
}

TARGET static void REPLAY(const Trace *in, Ledger *out)
{
    for (int lane = 0; lane < LANES; lane += WIDTH) {
        /* Slot zero denotes the root. Empty slots have age zero, strictly
           smaller than every timestamp. Each lane owns a separate tree. */
        Word parent[LENGTH + 1] = {0}, token[LENGTH + 1] = {0};
        Word children[LENGTH + 1] = {0}, age[LENGTH + 1] = {0};
        Word live = {0};
        for (int r = 0; r < in->requests; ++r) {
            Word cursor = {0}, hits = {0}, length;
            READ(length, in->length[r]);
            int longest = 0;
            for (int j = lane; j < lane + WIDTH; ++j)
                if (in->length[r][j] > longest)
                    longest = (int)in->length[r][j];
            for (int i = 0; i < longest; ++i) {
                Word active = GT(length, i), wanted;
                READ(wanted, in->token[r][i]);
                Word found = {0}, victim = {0}, old_parent = {0};
                Word oldest = found + REQUESTS * LENGTH + 1;
                for (int s = 1; s <= in->capacity; ++s) {
                    Word same = GT(age[s], 0) & EQ(parent[s], cursor) & EQ(token[s], wanted);
                    found |= same & s;
                    /* Every pinned strict ancestor has a child. Only the
                       cursor itself can be a pinned leaf during insertion. */
                    Word eligible = EQ(children[s], 0) & ~EQ(cursor, s);
                    Word take = eligible & GT(oldest, age[s]);
                    oldest = PICK(take, age[s], oldest);
                    victim = PICK(take, s, victim);
                    old_parent = PICK(take, parent[s], old_parent);
                }
                Word miss = active & EQ(found, 0);
                Word slot = (found | (miss & victim)) & active;
                hits += (active & ~miss) & 1;
                live += (miss & EQ(oldest, 0)) & 1;
                for (int s = 1; s <= in->capacity; ++s) {
                    Word touch = EQ(slot, s), insert = touch & miss;
                    parent[s] = PICK(insert, cursor, parent[s]);
                    token[s] = PICK(insert, wanted, token[s]);
                    age[s] = PICK(touch, r * LENGTH + i + 1, age[s]);
                    children[s] += (miss & EQ(cursor, s)) & 1;
                    children[s] -= (miss & EQ(old_parent, s)) & 1;
                }
                cursor = slot;
            }
            WRITE(out->hits[r], hits);
            WRITE(out->live[r], live);
        }
    }
}

#undef PICK
#undef READ
#undef WRITE
#undef TARGET
#undef Word
#undef WIDTH
#undef PREFILL
#undef REPLAY
#undef EQ
#undef GT
