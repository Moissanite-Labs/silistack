#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "fixtures.h"

enum { PER_FAMILY = 4096, MEASURE_BOUND = 52427200 };

static void mismatch(const char *test, const char *path, int d, int scale, int block)
{
    fprintf(stderr, "%s mismatch in %s (d=%d, scale=%d, block=%d)\n",
            test, path, d, scale, block);
    exit(1);
}

/* A direct binary dot product gives each Sylvester matrix sign without
   sharing the butterfly implementation. */
static void make_hadamard(int32_t *h, int d)
{
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            int sign = 1;
            for (int bits = i & j; bits; bits &= bits - 1) {
                sign = -sign;
            }
            h[i * d + j] = sign;
        }
    }
}

static void check_gram(const int32_t *matrix, int d, int norm2)
{
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            int64_t dot = 0;
            for (int k = 0; k < d; ++k) {
                dot += (int64_t)matrix[i * d + k] * matrix[j * d + k];
            }
            if (dot != (i == j ? norm2 : 0)) {
                mismatch("Gram matrix", "fixture", d, norm2, -1);
            }
        }
    }
}

static metrics reference_metrics(const int32_t *x, int d)
{
    uint64_t peak = 0, energy = 0;
    for (int i = 0; i < d; ++i) {
        const uint64_t magnitude = (uint64_t)llabs((long long)x[i]);
        peak = magnitude > peak ? magnitude : peak;
        energy += magnitude * magnitude;
    }
    return (metrics){peak * peak, energy};
}

/* For a non-zero vector these two integers represent the squared
   incoherence ratio. A zero block has the separate sentinel pair (0,0). */
static metrics check_measure(const backend *path, const int32_t *x, int d,
                             int scale, int block, metrics expected)
{
    const metrics got = path->measure(x, d);
    if (got.peak2 != expected.peak2 || got.energy != expected.energy ||
        got.peak2 > got.energy || got.peak2 * (uint64_t)d < got.energy) {
        mismatch("squared peak or energy", path->name, d, scale, block);
    }
    return got;
}

static metrics check_input(const int32_t *x, int d, int block)
{
    const metrics expected = reference_metrics(x, d);
    for (int p = 0; p < PATHS; ++p) {
        check_measure(&paths[p], x, d, 1, block, expected);
    }
    return expected;
}

typedef struct {
    int32_t y[MAX_D];
    metrics stats;
} result_block;

/* A scale of zero denotes the unnormalised Walsh transform. */
static void check_transform(const int32_t *x, int d, int block, uint64_t energy,
                            const int32_t *matrix, int scale, result_block *out)
{
    int32_t expected[MAX_D];
    for (int j = 0; j < d; ++j) {
        int64_t sum = 0;
        for (int i = 0; i < d; ++i) {
            sum += (int64_t)x[i] * matrix[i * d + j];
        }
        if (sum < -MEASURE_BOUND || sum > MEASURE_BOUND) {
            mismatch("output bound", "fixture", d, scale, block);
        }
        expected[j] = (int32_t)sum;
    }
    const metrics target = reference_metrics(expected, d);
    const int factor = scale == 0 ? d : scale * scale;
    if (target.energy != energy * (uint64_t)factor) {
        mismatch("norm identity", "fixture", d, scale, block);
    }
    for (int p = 0; p < PATHS; ++p) {
        const backend *path = &paths[p];
        int32_t y[MAX_D];
        for (int j = 0; j < MAX_D; ++j) {
            y[j] = INT32_MIN;
        }
        if (scale == 0) {
            path->fwht(x, y, d);
        } else {
            path->apply(x, matrix, y, d);
        }
        for (int j = 0; j < MAX_D; ++j) {
            if (y[j] != (j < d ? expected[j] : INT32_MIN)) {
                fprintf(stderr, "lane %d, got %" PRId32 "\n", j, y[j]);
                mismatch(scale == 0 ? "FWHT" : "apply", path->name, d, scale, block);
            }
        }
        const metrics got = check_measure(path, y, d, scale, block, target);
        if (p == 0 && out != NULL) {
            memcpy(out->y, y, (size_t)d * sizeof(*y));
            out->stats = got;
        }
    }
}

static void make_input(int32_t *x, int d, int block, uint32_t *state)
{
    const int activation = block < PER_FAMILY;
    const int index = block % PER_FAMILY;
    const int32_t limit = activation ? 32767 : 127;
    for (int i = 0; i < d; ++i) {
        if (index == 0) {
            x[i] = 0;
        } else if (index == 1) {
            x[i] = limit;
        } else if (index == 2) {
            x[i] = i % 2 ? limit : -limit;
        } else if (index < d + 3) {
            x[i] = i == index - 3 ? -limit : 0;
        } else {
            const int32_t range = activation && index % 2 ? 255 : limit;
            x[i] = (int32_t)(next_word(state) % (uint32_t)(2 * range + 1)) - range;
        }
    }
    if (activation && index >= d + 3 && index % 2) {
        x[index % d] = index % 4 == 1 ? limit : -limit;
    }
}

static void print_vector(const int32_t *x, int d)
{
    for (int i = 0; i < d; ++i) {
        printf(" %" PRId32, x[i]);
    }
}

static void run_width(int d, int fixtures)
{
    int32_t h[MAX_D * MAX_D] = {0}, m[MAX_D * MAX_D] = {0}, n[MAX_D * MAX_D] = {0};
    int32_t x[MAX_D] = {0};
    make_hadamard(h, d);
    make_matrix(m, d, 5);
    make_matrix(n, d, 25);
    check_gram(h, d, d);
    check_gram(m, d, 25);
    check_gram(n, d, 625);

    if (fixtures) {
        for (int i = 0; i < d; ++i) {
            x[i] = (i * 73 + 11) % 251 - 125;
        }
        const metrics input = check_input(x, d, 0);
        result_block hadamard, cayley;
        check_transform(x, d, 0, input.energy, h, 0, &hadamard);
        for (int scale = 5; scale <= 25; scale *= 5) {
            check_transform(x, d, 0, input.energy, scale == 5 ? m : n, scale, &cayley);
            printf("%d %d", d, scale);
            print_vector(x, d);
            print_vector(hadamard.y, d);
            print_vector(cayley.y, d);
            printf(" %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                   hadamard.stats.peak2, hadamard.stats.energy,
                   cayley.stats.peak2, cayley.stats.energy);
        }
        return;
    }

    /* Exercise 64-bit products and sums at the metric kernel's limit. */
    for (int i = 0; i < d; ++i) {
        x[i] = i % 2 ? MEASURE_BOUND : -MEASURE_BOUND;
    }
    check_input(x, d, -1);
    /* A dense, deliberately non-orthogonal stress case reaches the exact
       multiply-accumulate bound in every lane. Keep it out of the certificates. */
    int32_t dense[MAX_D * MAX_D], result[MAX_D];
    for (int i = 0; i < d; ++i) {
        x[i] = i % 2 ? -32767 : 32767;
        for (int j = 0; j < d; ++j) {
            dense[i * d + j] = (i + j) % 2 ? -25 : 25;
        }
    }
    for (int p = 0; p < PATHS; ++p) {
        paths[p].apply(x, dense, result, d);
        for (int j = 0; j < d; ++j) {
            if (result[j] != d * 32767 * (j % 2 ? -25 : 25)) {
                mismatch("apply", paths[p].name, d, 0, -1);
            }
        }
    }
    uint32_t state = UINT32_C(0xf52931a7) ^ (uint32_t)d;
    for (int b = 0; b < 2 * PER_FAMILY; ++b) {
        make_input(x, d, b, &state);
        const metrics input = check_input(x, d, b);
        check_transform(x, d, b, input.energy, h, 0, NULL);
        check_transform(x, d, b, input.energy, m, 5, NULL);
        check_transform(x, d, b, input.energy, n, 25, NULL);
    }
    printf("d=%d  activations=%d  synthetic weights=%d  "
           "scalar/AVX2/AVX-512F vs reference: 0 differing bits\n", d, PER_FAMILY, PER_FAMILY);
}

int main(int argc, char **argv)
{
    const int fixtures = argc == 2 && strcmp(argv[1], "--fixtures") == 0;
    if (argc != 1 && !fixtures) {
        fputs("Expected no arguments or --fixtures\n", stderr);
        return 2;
    }
    if (!have_vectors()) {
        return 77;
    }
    for (int d = 16; d <= MAX_D; d *= 2) {
        run_width(d, fixtures);
    }
    return 0;
}
