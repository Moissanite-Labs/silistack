#include "test.h"
#include "tensor.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

kernel *const paths[PATHS] = {scalar, avx2, avx512f};
const char *const names[PATHS] = {"scalar", "AVX2", "AVX-512F"};
static uint64_t compared_bits, blocks;
static size_t trial;

static void require(int condition, const char *claim)
{
    if (!condition) {
        fprintf(stderr, "verification failed at tensor %zu: %s\n", trial, claim);
        exit(EXIT_FAILURE);
    }
}

static uint32_t random_word(void)
{
    static uint32_t state = UINT32_C(0x6bc7d59b);
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int same(const struct moments *a, const struct moments *b)
{
    return a->sum == b->sum && a->energy == b->energy &&
           a->population == b->population && a->corrected == b->corrected;
}

static void compare(const struct evidence *a, const struct evidence *b, size_t n)
{
    require(same(&a->input, &b->input) && same(&a->image, &b->image), "moment bits");
    for (size_t j = 0; j < 2; ++j)
        require(!memcmp(a->residual[j], b->residual[j], n * sizeof(int32_t)), "residual bits");
    compared_bits += 8 * 64 + 2 * n * 32;
}

/* Sum around the first observation instead of accumulating raw squares. */
static void reference(const int32_t *x, size_t n, const struct moments *m,
                      const int32_t *residual)
{
    const int64_t count = (int64_t)n, origin = x[0];
    int64_t sum = 0, squares = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t d = x[i] - origin;
        sum += d;
        squares += d * d;
    }
    const int64_t scatter = count * squares - sum * sum;
    require(m->sum == sum + origin * count &&
            m->energy == squares + origin * (2 * sum + count * origin) &&
            m->corrected == scatter * count && m->population == scatter * (count - 1),
            "translated moments");
    for (size_t i = 0; i < n; ++i)
        require(residual[i] == count * (x[i] - origin) - sum, "translated residual");
}

static void check_block(enum family f, size_t n, int gain, int shift,
                        const int32_t *x, const int32_t *y)
{
    struct evidence base, other;
    require(scalar(f, n, gain, shift, x, y, &base), "valid block");
    reference(x, n, &base.input, base.residual[0]);
    reference(y, n, &base.image, base.residual[1]);
    for (size_t p = 1; p < PATHS; ++p) {
        require(paths[p](f, n, gain, shift, x, y, &other), names[p]);
        compare(&base, &other, n);
    }
    ++blocks;
}

static void edge_cases(void)
{
    int32_t x[MAX_N], y[MAX_N];
    for (size_t i = 0; i < MAX_N; ++i) {
        x[i] = i % 2 ? MAX_VALUE : -MAX_VALUE;
        y[i] = x[i];
    }
    for (size_t n = 2; n <= 65; ++n)
        check_block(BATCH, n, 1, 0, x, y);
    check_block(LAYER, MAX_N, 1, 0, x, y);
    for (size_t p = 0; p < PATHS; ++p) {
        struct evidence out;
        require(!paths[p](LAYER, MAX_N, MAX_GAIN, 0, x, y, &out), "overlarge gain image");
    }
    for (size_t i = 1; i < MAX_N; ++i)
        x[i] = y[i] = MAX_VALUE;
    check_block(GROUP, MAX_N, 1, 0, x, y);
    x[0] = y[0] = MAX_VALUE;
    check_block(RMS, MAX_N, 1, 0, x, y);

    const struct shape s = {2, 3, 1, 2};
    require(!pack(GROUP, s, 0, x, y) && !pack(BATCH, s, 3, x, y) &&
            !pack(LAYER, s, 2, x, y), "invalid partition");
    for (size_t p = 0; p < PATHS; ++p) {
        kernel *k = paths[p];
        struct evidence out;
        int32_t a[34] = {0}, b[34] = {0};
        require(!k(LAYER, 1, 1, 0, a, b, &out) &&
                !k(BATCH, MAX_N + 1, 1, 0, a, b, &out) &&
                !k(GROUP, 33, 1, 0, a, b, &out) &&
                !k(RMS, 33, 1, 0, a, b, &out), "degenerate input");
        a[0] = b[0] = 3;
        require(!k(LAYER, 33, -1, 0, a, b, &out) &&
                !k(GROUP, 33, MAX_GAIN + 1, 0, a, b, &out) &&
                !k(BATCH, 33, 1, 1, a, b, &out), "invalid map");
        for (size_t i = 0; i < 33; ++i)
            b[i] = a[i] + 1;
        require(!k(RMS, 33, 1, 1, a, b, &out), "RMS shift");
        b[0] = 3;
        for (size_t i = 1; i < 33; ++i)
            b[i] = 0;
        /* A permutation preserves every aggregate but changes direction.
           Test vector lanes and the scalar remainder independently. */
        for (size_t j = 0; j < 2; ++j) {
            const size_t pos = j ? 32 : 0;
            a[0] = b[0] = 0;
            a[pos] = b[pos + 1] = 3;
            require(!k(LAYER, 34, 1, 0, a, b, &out) &&
                    !k(RMS, 34, 1, 0, a, b, &out), "permuted coordinates");
            a[pos] = b[pos + 1] = 0;
        }
        for (size_t i = 0; i < 33; ++i) {
            a[i] = b[i] = i % 2 ? MAX_VALUE + 1 : INT32_MIN;
            require(!k(BATCH, 33, 1, 0, a, b, &out), "range");
            a[i] = b[i] = 0;
        }
    }
}

/* Generate a whole image using explicit indices, independently of pack(). */
static void exercise(enum family f, struct shape s, const int32_t *x)
{
    int32_t y[5 * MAX_N], row[MAX_N], image[MAX_N];
    const size_t g = f == GROUP ? s.groups : 1;
    const size_t count = f == BATCH ? s.channels : s.batches * g;
    const size_t size = s.batches * s.channels * s.sites;
    for (size_t i = 0; i < size; ++i) {
        const size_t c = (i / s.sites) % s.channels, b = i / (s.channels * s.sites);
        const size_t block = f == BATCH ? c : b * g + (c * g) / s.channels;
        const int gain = 1 + (int)((trial + block) % MAX_GAIN);
        const int shift = f == RMS ? 0 : 41 * (int)block - 300;
        y[i] = gain * x[i] + shift;
    }
    for (size_t k = 0; k < count; ++k) {
        const size_t n = pack(f, s, k, x, row);
        require(n == size / count && n == pack(f, s, k, y, image), "axis length");
        const int gain = 1 + (int)((trial + k) % MAX_GAIN);
        const int shift = f == RMS ? 0 : 41 * (int)k - 300;
        check_block(f, n, gain, shift, row, image);
    }
}

static void corpus(void)
{
    enum { TENSORS = 4096 };
    int32_t x[5 * MAX_N], perturbed[5 * MAX_N], before[MAX_N], after[MAX_N];
    for (trial = 0; trial < TENSORS; ++trial) {
        const size_t channels = 2 * (1 + random_word() % 4);
        const size_t groups[] = {1, channels, 2, channels / 2};
        const size_t batches = 2 + random_word() % 4;
        const size_t sites = 2 + random_word() % 127;
        const struct shape s = {batches, channels, sites, groups[trial % 4]};
        const size_t width = channels * s.sites;
        for (size_t i = 0; i < s.batches * width; ++i)
            x[i] = (int32_t)(random_word() % 8001) - 4000;
        /* Force non-constant site pairs even in the shortest groups. */
        for (size_t i = 0; i < s.batches * width; i += s.sites)
            x[i + 1] = x[i] + 1;
        exercise(LAYER, s, x);
        exercise(RMS, s, x);
        exercise(GROUP, s, x);
        exercise(BATCH, s, x);

        const size_t kept = trial % s.batches;
        for (size_t i = 0; i < s.batches * width; ++i)
            perturbed[i] = i / width == kept ? x[i] : 10000 - x[i];
        for (size_t j = 0; j < s.groups; ++j) {
            const size_t index = kept * s.groups + j;
            const size_t n = pack(GROUP, s, index, x, before);
            require(n == width / s.groups && n == pack(GROUP, s, index, perturbed, after) &&
                    !memcmp(before, after, n * sizeof *before), "group independence");
            check_block(GROUP, n, 1, 0, before, after);
        }
    }
    printf("tensors=%d all_four_families blocks=%" PRIu64
           " compared_bits=%" PRIu64 " differing_bits=0\n", TENSORS, blocks, compared_bits);
}

int main(int argc, char **argv)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("Verification requires AVX2 and AVX-512F.\n", stderr);
        return EXIT_FAILURE;
    }
    if (argc == 2 && !strcmp(argv[1], "--bench"))
        return benchmark();
    if (argc != 1)
        return EXIT_FAILURE;
    edge_cases();
    corpus();
    return EXIT_SUCCESS;
}
