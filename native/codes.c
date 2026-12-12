#include "engine.h"

#include <stdio.h>
#include <string.h>

enum { DEPTH = 9, CAPACITY = 1 << DEPTH };
static uint8_t lengths[SYMBOLS];
static unsigned codes[SYMBOLS], leaf[2 * CAPACITY];

int read_codes(const char *file)
{
    FILE *f = fopen(file, "rb");
    if (!f)
        return 0;
    int complete = fread(lengths, 1, SYMBOLS, f) == SYMBOLS &&
                   fgetc(f) == '\n' && fgetc(f) == EOF && !ferror(f);
    if (fclose(f) || !complete)
        return 0;

    /* Measure the Kraft sum in units of one leaf at maximum depth. */
    unsigned units = 0;
    for (unsigned i = 0; i < SYMBOLS; ++i) {
        if (lengths[i] < '1' || lengths[i] > '0' + DEPTH)
            return 0;
        lengths[i] -= '0';
        units += CAPACITY >> lengths[i];
    }
    if (units != CAPACITY)
        return 0;

    /* Canonical order is by length, then token number. At each descent
       check that no shorter code already terminates on this branch. */
    memset(leaf, 0, sizeof leaf);
    unsigned next = 0;
    for (unsigned d = 1; d <= DEPTH; ++d) {
        next <<= 1;
        for (unsigned i = 0; i < SYMBOLS; ++i) {
            if (lengths[i] != d)
                continue;
            if (next >= (1u << d))
                return 0;
            unsigned node = 1;
            for (unsigned j = d; j; --j) {
                if (leaf[node])
                    return 0;
                node = 2 * node + ((next >> (j - 1)) & 1u);
            }
            if (leaf[node])
                return 0;
            leaf[node] = i + 1;
            codes[i] = next++;
        }
    }
    /* The equal-frequency tree breaks ties by increasing token number. */
    for (unsigned i = 0; i < SYMBOLS; ++i)
        if (lengths[i] != (i < 12 ? 9 : 8))
            return 0;
    return 1;
}

static const struct {
    unsigned size;
    uint8_t bytes[5];
} merged[] = {{2, "bc"}, {2, "ab"}, {2, "cd"}, {2, "aa"}, {4, "aaaa"}, {4, "abab"}};

static unsigned token_id(const uint8_t *bytes, unsigned size)
{
    if (size == 1)
        return bytes[0];
    for (unsigned i = 0; i < SYMBOLS - 256; ++i)
        if (size == merged[i].size && !memcmp(bytes, merged[i].bytes, size))
            return i + 256;
    return SYMBOLS;
}

static int decode(const uint8_t *bits, unsigned used, const uint8_t *raw, unsigned n)
{
    unsigned node = 1, offset = 0;
    for (unsigned i = 0; i < used; ++i) {
        node = 2 * node + bits[i];
        if (node >= 2 * CAPACITY)
            return 0;
        if (!leaf[node])
            continue;
        unsigned id = leaf[node] - 1;
        if (id < 256) {
            if (offset == n || id != raw[offset++])
                return 0;
        } else {
            unsigned size = merged[id - 256].size;
            if (offset + size > n || memcmp(raw + offset, merged[id - 256].bytes, size))
                return 0;
            offset += size;
        }
        node = 1;
    }
    return node == 1 && offset == n;
}

enum route { GREEDY, EXACT, ROUNDED };

static int path(const uint32_t *r, const uint8_t *raw, enum route which)
{
    unsigned n = r[0], ends = (r[12] >> (8 * which)) & 255u;
    unsigned parents = which == EXACT ? r[13] : which == ROUNDED ? r[23] : 0;
    if ((ends >> n) || (parents >> (3 * n)))
        return 0;
    uint8_t bits[8 * DEPTH];
    unsigned used = 0, start = 0, count = 0, paid = 0;
    float rounded = 0;
    for (unsigned i = 1; i <= n; ++i) {
        int on_path = (ends >> (i - 1)) & 1u;
        if (!on_path && which == GREEDY)
            continue;
        unsigned width = which == GREEDY ? i - start : (parents >> (3 * (i - 1))) & 7u;
        if (!width || width > i)
            return 0;
        unsigned id = token_id(raw + i - width, width);
        if (id == SYMBOLS)
            return 0;
        unsigned cost = r[id < 256 ? 3 : 4 + id - 256];
        if (which == EXACT) {
            uint64_t prefix = i == width ? 0 : r[13 + i - width];
            if (prefix + cost != r[13 + i])
                return 0;
        }
        if (!on_path)
            continue;
        if (i - width != start)
            return 0;
        for (unsigned j = lengths[id]; j; --j)
            bits[used++] = (codes[id] >> (j - 1)) & 1u;
        start = i;
        ++count;
        paid += cost;
        rounded += (float)cost;
    }
    if (start != n || count > n || n > 4 * count)
        return 0;
    if (which != ROUNDED && count != ((r[12] >> (24 + 4 * which)) & 15u))
        return 0;
    unsigned optimum = n ? r[13 + n] : 0;
    unsigned claimed = which == EXACT ? optimum : r[which == GREEDY ? 24 : 25];
    if (paid != claimed || paid < optimum || (which == ROUNDED && (uint32_t)rounded != r[22]))
        return 0;
    return decode(bits, used, raw, n);
}

int verify_paths(const uint32_t *data, size_t count, size_t stride)
{
    for (size_t row = 0; row < count; ++row) {
        uint32_t r[COLS];
        for (unsigned i = 0; i < COLS; ++i)
            r[i] = data[i * stride + row];
        unsigned n = r[0];
        if (n > 8 || !r[26] || r[26] > 128 || (r[11] >> 16))
            return 0;
        for (unsigned i = n; i < 8; ++i)
            if (r[14 + i])
                return 0;
        unsigned ends = (1u << n) - 1u;
        for (unsigned rank = 0; rank < 6; ++rank) {
            unsigned cut = (r[10 + rank / 4] >> (8 * (rank % 4))) & 255u;
            if (cut & ~ends)
                return 0;
            ends ^= cut;
        }
        if (ends != (r[12] & 255u))
            return 0;
        uint8_t raw[8];
        for (unsigned i = 0; i < n; ++i)
            raw[i] = (uint8_t)(r[1 + i / 4] >> (8 * (i % 4)));
        if (!path(r, raw, GREEDY) || !path(r, raw, EXACT) || !path(r, raw, ROUNDED))
            return 0;
    }
    return 1;
}
