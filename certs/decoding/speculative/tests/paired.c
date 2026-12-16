/* Compare the actual functions with a stream of externally computed answers.
   subjects.inc declares the renamed source mutants and builds the table. */
#include "tickets.h"
#include <stdio.h>
#include <string.h>

struct subject {
    uint32_t (*scan)(const uint32_t *, const uint32_t *, size_t, uint32_t *, uint32_t *);
    size_t (*draw)(const uint32_t *, size_t, uint32_t);
    int (*verify)(const uint32_t *, const uint32_t *, size_t, uint32_t,
                  const uint32_t *, const uint32_t *, uint32_t);
    size_t (*emit)(const uint32_t *, const uint32_t *, const uint32_t *, size_t, uint64_t);
    uint64_t (*cell)(const uint32_t *, const uint32_t *, uint32_t, size_t, size_t);
};
#include "subjects.inc"

static int matches(const struct subject *s, const uint64_t row[21])
{
    uint32_t p[3], q[3], r[3], c[3], qc[3], out[3], prefix[3];
    uint32_t d = row[1], overlap = row[2];
    uint64_t x = row[3], y = row[4], answer = row[5];
    for (size_t i = 0; i < 3; ++i) {
        p[i] = row[6+i];
        q[i] = row[9+i];
        r[i] = row[12+i];
        c[i] = row[15+i];
        qc[i] = row[18+i];
    }
    switch (row[0]) {
    case 0:
        return s->scan(p, q, 3, out, prefix) == overlap &&
               !memcmp(r, out, sizeof r) && !memcmp(c, prefix, sizeof c);
    case 1:
        return s->draw(c, 3, x) == answer;
    case 2:
        return (uint64_t)s->verify(p, q, 3, d, r, c, overlap) == answer;
    case 3:
        return s->emit(p, qc, c, 3, x) == answer;
    case 4:
        return s->cell(p, q, d - overlap, x, y) == answer;
    default:
        return 0;
    }
}

int main(void)
{
    enum { count = sizeof subjects / sizeof subjects[0] };
    size_t first[count] = {0};
    uint64_t row[21];
    size_t index = 0;
    while (fread(row, sizeof row, 1, stdin) == 1) {
        ++index;
        for (size_t i = 0; i < count; ++i)
            if (!first[i] && !matches(&subjects[i], row))
                first[i] = index;
    }
    if (ferror(stdin) || !index)
        return 1;
    printf("%zu\n", index);
    for (size_t i = 0; i < count; ++i)
        printf("%zu\n", first[i]);
    return 0;
}
