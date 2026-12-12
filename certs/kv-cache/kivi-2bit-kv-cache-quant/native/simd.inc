/* The two vector widths share the traversal. unpack reads exactly
   LANES / 4 bytes, so even the last full vector needs no extra padding. */
void KEY_KERNEL(const Block *b, int32_t *out)
{
    const size_t d = b->channels;
    const size_t pitch = (d + 3) / 4;
    for (size_t t = 0; t < b->tokens; ++t) {
        const size_t base = (t / b->group) * d;
        const uint8_t *row = b->keys + t * pitch;
        Vec sums = splat(0);
        size_t j = 0;
        for (; j + LANES <= d; j += LANES) {
            Vec c = unpack(row + j / 4);
            Vec s = load(b->key_s + base + j);
            Vec z = load(b->key_z + base + j);
            Vec k = add(z, mul(s, c));
            sums = add(sums, mul(load(b->q + j), k));
        }
        int32_t sum = reduce(sums);
        for (; j < d; ++j) {
            int32_t key = b->key_z[base + j] + b->key_s[base + j] * code(row, j);
            sum += b->q[j] * key;
        }
        out[t] = sum;
    }
}

void VALUE_KERNEL(const Block *b, int32_t *out)
{
    const size_t d = b->channels;
    const size_t pitch = (d + 3) / 4;
    memset(out, 0, d * sizeof(*out));
    size_t m = 0;
    for (size_t t = 0; t < b->tokens; ++t) {
        const uint8_t *row = b->values + t * pitch;
        const int32_t w = b->weights[t];
        for (size_t start = 0; start < d; start += b->group, ++m) {
            const size_t end = start + b->group < d ? start + b->group : d;
            const int32_t z = b->value_z[m], s = b->value_s[m];
            size_t j = start;
            /* A group may begin part-way through a packed byte. */
            for (; j < end && j % 4 != 0; ++j) {
                out[j] += w * (z + s * code(row, j));
            }
            for (; j + LANES <= end; j += LANES) {
                Vec c = unpack(row + j / 4);
                Vec v = add(splat(z), mul(splat(s), c));
                Vec acc = add(load(out + j), mul(splat(w), v));
                store(out + j, acc);
            }
            for (; j < end; ++j) {
                out[j] += w * (z + s * code(row, j));
            }
        }
    }
}
