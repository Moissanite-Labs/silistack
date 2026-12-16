/* Check each implementation against the uncompressed, independently generated rows. */
#include "implementations.h"

#include <inttypes.h>
#include <string.h>

static void require(bool condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "check failed: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static void *allocate(size_t size)
{
    void *p = malloc(size);
    require(p != NULL, "allocation");
    return p;
}

static int number(int low, int high)
{
    int v;
    require(scanf("%d", &v) == 1 && low <= v && v <= high, "fixture number");
    return v;
}

static uint64_t differing_bits(uint32_t v)
{
    uint64_t n = 0;
    for (; v; v &= v - 1)
        ++n;
    return n;
}

static void check_block(size_t rows, size_t k)
{
    const size_t stride = (k + 4) / 5;
    int8_t *x = allocate(k);
    uint8_t *packed = allocate(rows * stride);
    int8_t *reference = allocate(rows * k);
    int8_t *trits = allocate(k);
    int32_t *expected = allocate(rows * sizeof *expected);
    int32_t *out = allocate(rows * sizeof *out);

    for (size_t j = 0; j < k; ++j)
        x[j] = (int8_t)number(-127, 127);
    for (size_t r = 0; r < rows; ++r) {
        expected[r] = number(-127 * (int)k, 127 * (int)k);
        for (size_t i = 0; i < stride; ++i)
            packed[r * stride + i] = (uint8_t)number(0, 242);
        char sign;
        require(scanf(" %c", &sign) == 1, "missing trit string");
        int32_t dot = 0;
        for (size_t j = 0; j < k; ++j) {
            int ch = j == 0 ? sign : getchar();
            require(ch == '-' || ch == '0' || ch == '+', "trit string");
            int8_t q = (int8_t)((ch == '+') - (ch == '-'));
            reference[r * k + j] = q;
            dot += q * x[j];
        }
        require(dot == expected[r], "independent dot product");
    }

    bool mismatch = false;
    for (size_t p = 0; p < ENGINE_COUNT; ++p) {
        const struct implementation *engine = &engines[p];
        uint64_t bits = 0;
        for (size_t r = 0; r < rows; ++r) {
            memset(trits, 0x55, k);
            require(engine->unpack(packed + r * stride, k, trits), "valid unpack");
            for (size_t j = 0; j < k; ++j)
                bits += differing_bits((uint8_t)trits[j] ^ (uint8_t)reference[r * k + j]);
        }
        matrix_fn methods[] = {engine->gemv, engine->lut4};
        for (size_t m = 0; m < 2; ++m) {
            memset(out, 0x55, rows * sizeof *out);
            require(methods[m](packed, rows, k, x, out), "valid product");
            for (size_t r = 0; r < rows; ++r)
                bits += differing_bits((uint32_t)out[r] ^ (uint32_t)expected[r]);
        }
        if (bits) {
            fprintf(stderr, "mismatch: %s rows=%zu k=%zu bits=%" PRIu64 "\n",
                    engine->name, rows, k, bits);
            mismatch = true;
            break;
        }
    }
    free(out);
    free(expected);
    free(trits);
    free(reference);
    free(packed);
    free(x);
    if (mismatch)
        exit(EXIT_FAILURE);
}

static void check_fixtures(void)
{
    size_t total = 0, trits = 0;
    for (;;) {
        size_t rows = (size_t)number(0, 256);
        size_t k = (size_t)number(0, 2048);
        if (rows == 0 && k == 0)
            break;
        require(rows && k, "empty block");
        check_block(rows, k);
        total += rows;
        trits += rows * k;
    }
    char extra;
    require(scanf(" %c", &extra) == EOF && !ferror(stdin), "trailing fixture data");
    require(total == 8049 && trits == 2012906, "incomplete fixture corpus");
    printf("Scalar / AVX2 / AVX-512F: %zu rows, %zu trits, "
           "unpack + GEMV + LUT4, 0 differing bits.\n", total, trits);
}

/* A mutation counts once only if *all* applicable entry points reject it. */
static void check_corruption(void)
{
    enum { WIDTH = 335, BYTES = WIDTH / 5 };
    uint8_t bytes[BYTES];
    int8_t x[WIDTH], trits[WIDTH];
    int32_t out;
    size_t killed = 0;
    memset(x, 127, sizeof x);
    memset(bytes, 121, sizeof bytes); /* neutral digits, also canonical padding */
    for (size_t p = 0; p < ENGINE_COUNT; ++p) {
        const struct implementation *e = &engines[p];
        require(e->unpack(bytes, WIDTH, trits) &&
                e->gemv(bytes, 1, WIDTH, x, &out) && out == 0 &&
                e->lut4(bytes, 1, WIDTH, x, &out) && out == 0, "clean control");
    }
    /* Exercise a full vector and the final short block. */
    const size_t positions[] = {15, BYTES - 1};
    for (size_t i = 0; i < 2; ++i) {
        for (unsigned code = 243; code <= 255; ++code) {
            bytes[positions[i]] = (uint8_t)code;
            for (size_t p = 0; p < ENGINE_COUNT; ++p) {
                const struct implementation *e = &engines[p];
                require(!e->unpack(bytes, WIDTH, trits) &&
                        !e->gemv(bytes, 1, WIDTH, x, &out) &&
                        !e->lut4(bytes, 1, WIDTH, x, &out), "illegal byte survived");
            }
            bytes[positions[i]] = 121;
            ++killed;
        }
    }
    /* A legal byte with an incorrect high padding digit must also fail. */
    for (size_t missing = 1; missing < 5; ++missing) {
        size_t k = WIDTH - missing;
        bytes[BYTES - 1] = 121 + 81;
        for (size_t p = 0; p < ENGINE_COUNT; ++p) {
            const struct implementation *e = &engines[p];
            require(!e->unpack(bytes, k, trits) && !e->gemv(bytes, 1, k, x, &out) &&
                    !e->lut4(bytes, 1, k, x, &out), "padding mutation survived");
        }
        bytes[BYTES - 1] = 121;
        ++killed;
    }
    x[WIDTH - 1] = INT8_MIN;
    for (size_t p = 0; p < ENGINE_COUNT; ++p) {
        const struct implementation *e = &engines[p];
        require(!e->gemv(bytes, 1, WIDTH, x, &out) && !e->lut4(bytes, 1, WIDTH, x, &out),
                "asymmetric activation survived");
    }
    ++killed;
    require(killed == 31, "incomplete corruption suite");
    printf("Native input mutations killed: %zu/31 (includes 243..255 twice).\n", killed);
}

static void check_bounds(void)
{
    const size_t k = TERNARY_MAX_K;
    const size_t stride = (k + 4) / 5;
    uint8_t *packed = allocate(2 * stride);
    int8_t *x = allocate(k);
    int8_t trit;
    int32_t out[2];
    memset(packed, 242, stride);
    memset(packed + stride, 0, stride);
    memset(x, 127, k);
    for (size_t p = 0; p < ENGINE_COUNT; ++p) {
        const struct implementation *e = &engines[p];
        require(!e->unpack(packed, 0, &trit) && !e->unpack(packed, k + 1, &trit)
                && !e->unpack(NULL, 5, &trit), "unpack guard");
        matrix_fn methods[] = {e->gemv, e->lut4};
        for (size_t m = 0; m < 2; ++m) {
            matrix_fn fn = methods[m];
            require(!fn(packed, 1, 0, x, out) && !fn(packed, 0, 5, x, out)
                    && !fn(packed, SIZE_MAX, 10, x, out)
                    && !fn(packed, 1, k + 1, x, out) && !fn(packed, 1, 5, NULL, out),
                    "dimension or pointer guard");
            require(fn(packed, 2, k, x, out) &&
                    out[0] == INT32_C(2147483640) && out[1] == -INT32_C(2147483640),
                    "full signed accumulator boundary");
        }
    }
    free(x);
    free(packed);
    printf("All six matrix paths reached ±2147483640 at K=%zu and rejected K+1.\n", k);
}

int main(void)
{
    require_vector_support();
    check_fixtures();
    check_corruption();
    check_bounds();
    return EXIT_SUCCESS;
}
