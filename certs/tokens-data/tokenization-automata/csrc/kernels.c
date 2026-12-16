#include "kernels.h"

#include <stdlib.h>
#include <string.h>

#if !defined(TC_SCALAR_ONLY) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__i386__) || defined(__x86_64__))
#include <immintrin.h>
#define TC_SIMD 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#else
#define TC_SIMD 0
#endif

int tc_available(int isa)
{
#if TC_SIMD
    if (isa == TC_AVX2)
        return !!__builtin_cpu_supports("avx2");
    if (isa == TC_AVX512F)
        return !!__builtin_cpu_supports("avx512f");
#endif
    return isa == TC_SCALAR;
}

static uint8_t classify(uint8_t x)
{
    if (x >= 128)
        return 8;
    if (x >= '0' && x <= '9')
        return 1;
    if ((x | 32) >= 'a' && (x | 32) <= 'z')
        return 2;
    return (x == ' ' || x == '\t' || x == '\n' || x == '\r') ? 4 : 0;
}

#if TC_SIMD
static AVX2 __m256i between(__m256i x, char lo, char hi)
{
    return _mm256_and_si256(_mm256_cmpgt_epi8(x, _mm256_set1_epi8(lo - 1)),
                            _mm256_cmpgt_epi8(_mm256_set1_epi8(hi + 1), x));
}

static AVX2 size_t scan256(const uint8_t *bytes, size_t n, uint8_t *classes)
{
    size_t i = 0;
    for (; n - i >= 32; i += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(bytes + i));
        __m256i lower = _mm256_or_si256(x, _mm256_set1_epi8(32));
        __m256i letters = between(lower, 'a', 'z');
        __m256i digits = between(x, '0', '9');
        __m256i spaces = _mm256_or_si256(
            between(x, '\t', '\n'),
            _mm256_or_si256(_mm256_cmpeq_epi8(x, _mm256_set1_epi8(' ')),
                            _mm256_cmpeq_epi8(x, _mm256_set1_epi8('\r'))));
        __m256i high = _mm256_cmpgt_epi8(_mm256_setzero_si256(), x);
        __m256i result = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(letters, _mm256_set1_epi8(2)),
                            _mm256_and_si256(digits, _mm256_set1_epi8(1))),
            _mm256_or_si256(_mm256_and_si256(high, _mm256_set1_epi8(8)),
                            _mm256_and_si256(spaces, _mm256_set1_epi8(4))));
        _mm256_storeu_si256((__m256i *)(classes + i), result);
    }
    return i;
}

/* Widen before comparisons, so byte operations need no AVX-512BW. */
static AVX512 __mmask16 in_range(__m512i x, int lo, int hi)
{
    return _mm512_cmple_epu32_mask(_mm512_sub_epi32(x, _mm512_set1_epi32(lo)),
                                    _mm512_set1_epi32(hi - lo));
}

static AVX512 size_t scan512(const uint8_t *bytes, size_t n, uint8_t *classes)
{
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        __m512i x = _mm512_cvtepu8_epi32(
            _mm_loadu_si128((const __m128i *)(bytes + i)));
        __m512i lower = _mm512_or_si512(x, _mm512_set1_epi32(32));
        __mmask16 spaces = in_range(x, '\t', '\n')
                         | _mm512_cmpeq_epi32_mask(x, _mm512_set1_epi32(' '))
                         | _mm512_cmpeq_epi32_mask(x, _mm512_set1_epi32('\r'));
        __m512i y = _mm512_maskz_set1_epi32(in_range(x, '0', '9'), 1);
        y = _mm512_mask_set1_epi32(y, in_range(lower, 'a', 'z'), 2);
        y = _mm512_mask_set1_epi32(y, spaces, 4);
        y = _mm512_mask_set1_epi32(y, in_range(x, 128, 255), 8);
        _mm_storeu_si128((__m128i *)(classes + i), _mm512_cvtepi32_epi8(y));
    }
    return i;
}

static AVX2 size_t and256(const uint64_t *a, const uint64_t *b, size_t n,
                          uint64_t *out)
{
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i *)(b + i));
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_and_si256(x, y));
    }
    return i;
}

static AVX512 size_t and512(const uint64_t *a, const uint64_t *b, size_t n,
                            uint64_t *out)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m512i x = _mm512_loadu_si512(a + i);
        __m512i y = _mm512_loadu_si512(b + i);
        _mm512_storeu_si512(out + i, _mm512_and_si512(x, y));
    }
    return i;
}
#endif

int tc_scan(int isa, const uint8_t *bytes, size_t n, uint8_t *classes)
{
    if (!tc_available(isa))
        return TC_UNSUPPORTED;
    if (n && (!bytes || !classes))
        return TC_INVALID;
    size_t i = 0;
#if TC_SIMD
    if (isa == TC_AVX2)
        i = scan256(bytes, n, classes);
    if (isa == TC_AVX512F)
        i = scan512(bytes, n, classes);
#endif
    for (; i < n; i++)
        classes[i] = classify(bytes[i]);
    return TC_OK;
}

int tc_and(int isa, const uint64_t *a, const uint64_t *b, size_t words,
           uint64_t *out)
{
    if (!tc_available(isa))
        return TC_UNSUPPORTED;
    if (words > SIZE_MAX / sizeof(*out) || (words && (!a || !b || !out)))
        return TC_INVALID;
    size_t i = 0;
#if TC_SIMD
    if (isa == TC_AVX2)
        i = and256(a, b, words, out);
    if (isa == TC_AVX512F)
        i = and512(a, b, words, out);
#endif
    for (; i < words; i++)
        out[i] = a[i] & b[i];
    return TC_OK;
}

/* Rank r is stored as r+1, leaving 0 for an absent pair. Original
   positions survive as handles for the left ends of merged tokens. */
struct ranks {
    const uint32_t *pairs;
    int *base;
    uint32_t *sparse;
    size_t mask;
};

struct bucket { uint32_t first, last; };
struct event { uint32_t left, next; };
struct links { uint32_t prev, next; };

struct agenda {
    struct bucket *buckets;
    struct event *events;
    uint32_t used;
};

/* Open addressing with an exact pair comparison on every hit. */
static uint32_t *slot(const struct ranks *map, uint32_t a, uint32_t b)
{
    uint64_t h = ((uint64_t)a << 32) | b;
    h ^= h >> 33;
    h *= UINT64_C(0xff51afd7ed558ccd);
    h ^= h >> 33;
    size_t i = h & map->mask;
    while (map->sparse[i]) {
        size_t r = map->sparse[i] - 1;
        if (map->pairs[2*r] == a && map->pairs[2*r + 1] == b)
            break;
        i = (i + 1) & map->mask;
    }
    return &map->sparse[i];
}

static int init_ranks(struct ranks *map, size_t nrules)
{
    size_t capacity = 1;
    while (capacity < 2 * nrules)
        capacity *= 2;
    map->mask = capacity - 1;
    map->sparse = calloc(capacity, sizeof(*map->sparse));
    map->base = calloc(65536, sizeof(*map->base));
    if (!map->base || !map->sparse)
        return TC_NOMEM;
    for (size_t r = 0; r < nrules; r++) {
        uint32_t a = map->pairs[2*r], b = map->pairs[2*r + 1];
        if (a >= 256 + r || b >= 256 + r)
            return TC_INVALID;
        if (a < 256 && b < 256) {
            int *entry = &map->base[a | (b << 8)];
            if (*entry)
                return TC_INVALID;
            *entry = (int)(r + 1);
        } else {
            uint32_t *entry = slot(map, a, b);
            if (*entry)
                return TC_INVALID;
            *entry = (uint32_t)(r + 1);
        }
    }
    return TC_OK;
}

static inline void enqueue(struct agenda *agenda, uint32_t rank, uint32_t left)
{
    if (!rank)
        return;
    uint32_t index = ++agenda->used;
    struct bucket *bucket = &agenda->buckets[rank];
    agenda->events[index] = (struct event){left, 0};
    if (bucket->last)
        agenda->events[bucket->last].next = index;
    else
        bucket->first = index;
    bucket->last = index;
}

#if TC_SIMD
/* A vector of w adjacent pairs consumes w+1 input bytes. Read the
   low and high components separately, including across vector edges. */
static AVX2 size_t screen256(const uint8_t *p, size_t n, const int *base,
                            struct agenda *agenda)
{
    size_t i = 0;
    for (; n - i >= 9; i += 8) {
        __m256i a = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(p+i)));
        __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(p+i+1)));
        __m256i keys = _mm256_or_si256(a, _mm256_slli_epi32(b, 8));
        __m256i hits = _mm256_i32gather_epi32(base, keys, 4);
        __m256i mask = _mm256_cmpgt_epi32(hits, _mm256_setzero_si256());
        unsigned bits = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(mask));
        int ranks[8];
        _mm256_storeu_si256((__m256i *)ranks, hits);
        while (bits) {
            unsigned j = (unsigned)__builtin_ctz(bits);
            enqueue(agenda, ranks[j], i+j);
            bits &= bits - 1;
        }
    }
    return i;
}

static AVX512 size_t screen512(const uint8_t *p, size_t n, const int *base,
                              struct agenda *agenda)
{
    size_t i = 0;
    for (; n - i >= 17; i += 16) {
        __m512i a = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p+i)));
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p+i+1)));
        __m512i keys = _mm512_or_si512(a, _mm512_slli_epi32(b, 8));
        __m512i hits = _mm512_i32gather_epi32(keys, base, 4);
        unsigned bits = _mm512_cmpgt_epi32_mask(hits, _mm512_setzero_si512());
        int ranks[16];
        _mm512_storeu_si512(ranks, hits);
        while (bits) {
            unsigned j = (unsigned)__builtin_ctz(bits);
            enqueue(agenda, ranks[j], i+j);
            bits &= bits - 1;
        }
    }
    return i;
}
#endif

static void screen(int isa, const uint8_t *p, size_t n, const int *base,
                   struct agenda *agenda)
{
    size_t i = 0;
#if TC_SIMD
    if (isa == TC_AVX2)
        i = screen256(p, n, base, agenda);
    if (isa == TC_AVX512F)
        i = screen512(p, n, base, agenda);
#else
    (void)isa;
#endif
    for (; i + 1 < n; i++)
        enqueue(agenda, base[p[i] | ((unsigned)p[i + 1] << 8)], i);
}

/* A new edge contains the newly minted ID, so its rank can only grow.
   FIFO gives leftmost ties by induction on rank. All events of a given
   pair arise at the birth of its later-ranked child, in position order.
   For identical children this is the right child's birth. Earlier merges
   can invalidate queued edges, so check both endpoints before use. */
static size_t rewrite(const struct ranks *map, size_t nrules,
                      struct agenda *agenda, struct links *links,
                      uint32_t *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        links[i] = (struct links){i ? i-1 : n, i+1};
    for (uint32_t r = 0; r < nrules; r++) {
        for (uint32_t k = agenda->buckets[r+1].first; k;
             k = agenda->events[k].next) {
            uint32_t i = agenda->events[k].left;
            uint32_t j = links[i].next;
            if (out[i] != map->pairs[2*r] || j == n || out[j] != map->pairs[2*r+1])
                continue;
            uint32_t prev = links[i].prev, next = links[j].next;
            out[i] = 256 + r;
            out[j] = UINT32_MAX;
            links[i].next = next;
            if (prev != n)
                enqueue(agenda, *slot(map, out[prev], out[i]), prev);
            if (next != n) {
                links[next].prev = i;
                enqueue(agenda, *slot(map, out[i], out[next]), i);
            }
        }
    }
    size_t count = 0;
    for (uint32_t i = 0; i < n; i = links[i].next)
        out[count++] = out[i];
    return count;
}

int tc_encode(int isa, const uint8_t *bytes, size_t n, const uint32_t *pairs,
              size_t nrules, uint32_t *out, size_t *count)
{
    if (!tc_available(isa))
        return TC_UNSUPPORTED;
    if (!count || (n && (!bytes || !out)) || (nrules && !pairs) ||
        n > UINT32_MAX / 3 || n > SIZE_MAX / (3 * sizeof(struct event)) ||
        nrules > INT32_MAX || nrules > SIZE_MAX / (4 * sizeof(uint32_t)))
        return TC_INVALID;

    *count = 0;
    struct ranks map = {.pairs = pairs};
    struct agenda agenda = {0};
    struct links *links = NULL;
    int status = nrules ? init_ranks(&map, nrules) : TC_OK;
    if (status != TC_OK)
        goto done;
    for (size_t i = 0; i < n; i++)
        out[i] = bytes[i];
    if (n < 2 || !nrules) {
        *count = n;
        goto done;
    }
    /* n-1 initial edges plus at most two new ones per successful
       merge, with event index zero reserved for an empty list. */
    agenda.events = malloc(3 * n * sizeof(*agenda.events));
    agenda.buckets = calloc(nrules + 1, sizeof(*agenda.buckets));
    if (!agenda.events || !agenda.buckets) {
        status = TC_NOMEM;
        goto done;
    }
    screen(isa, bytes, n, map.base, &agenda);
    if (!agenda.used) {
        *count = n;
        goto done;
    }
    links = malloc(n * sizeof(*links));
    if (!links) {
        status = TC_NOMEM;
        goto done;
    }
    *count = rewrite(&map, nrules, &agenda, links, out, n);

done:
    free(links);
    free(agenda.buckets);
    free(agenda.events);
    free(map.base);
    free(map.sparse);
    return status;
}

/* Store predecessors in one flat array. Repeated labels with the same
   endpoints simply repeat a neighbor, and each state enters the queue
   at most once. */
static int live_states(const uint32_t *table, size_t states,
                       const uint8_t *finals, uint8_t *live)
{
    size_t edges = 256 * states;
    size_t *begin = calloc(states + 1, sizeof(*begin));
    uint32_t *pred = malloc(edges * sizeof(*pred));
    uint32_t *queue = malloc(states * sizeof(*queue));
    int status = TC_OK;
    if (!begin || !pred || !queue) {
        status = TC_NOMEM;
        goto done;
    }
    for (size_t i = 0; i < edges; i++) {
        if (table[i] >= states) {
            status = TC_INVALID;
            goto done;
        }
        begin[table[i]]++;
    }
    /* Cumulative counts give exclusive ends. Inserting backwards
       converts these in place to the start of each state's slice. */
    size_t tail = 0;
    for (size_t q = 0; q < states; q++) {
        if (finals[q] > 1) {
            status = TC_INVALID;
            goto done;
        }
        live[q] = finals[q];
        if (live[q])
            queue[tail++] = q;
        if (q)
            begin[q] += begin[q-1];
    }
    begin[states] = edges;
    for (size_t i = 0; i < edges; i++)
        pred[--begin[table[i]]] = i / 256;

    for (size_t head = 0; head < tail; head++) {
        size_t q = queue[head];
        for (size_t i = begin[q]; i < begin[q+1]; i++) {
            uint32_t p = pred[i];
            if (!live[p]) {
                live[p] = 1;
                queue[tail++] = p;
            }
        }
    }

done:
    free(queue);
    free(pred);
    free(begin);
    return status;
}

int tc_dfa(const uint32_t *table, size_t states, const uint8_t *finals,
           const uint8_t *blob, const size_t *offsets, size_t vocab,
           uint8_t *live, uint32_t *lift, uint64_t *masks)
{
    size_t words = vocab / 64 + (vocab % 64 != 0);
    if (!table || !states || !finals || !live || !offsets || offsets[0] ||
        (vocab && (!blob || !lift || !masks)) || states > UINT32_MAX ||
        states > SIZE_MAX / (256 * sizeof(*table)) ||
        vocab >= SIZE_MAX / sizeof(*offsets) ||
        vocab > SIZE_MAX / states / sizeof(*lift) ||
        words > SIZE_MAX / states / sizeof(*masks))
        return TC_INVALID;
    for (size_t i = 0; i < vocab; i++) {
        if (offsets[i+1] <= offsets[i])
            return TC_INVALID;
    }
    int status = live_states(table, states, finals, live);
    if (status != TC_OK || !vocab)
        return status;

    memset(masks, 0, words * states * sizeof(*masks));
    for (size_t q = 0; q < states; q++) {
        for (size_t t = 0; t < vocab; t++) {
            size_t dest = q;
            for (size_t k = offsets[t]; k < offsets[t+1]; k++)
                dest = table[dest * 256 + blob[k]];
            lift[q * vocab + t] = dest;
            if (live[dest])
                masks[q * words + t / 64] |= UINT64_C(1) << (t % 64);
        }
    }
    return TC_OK;
}
