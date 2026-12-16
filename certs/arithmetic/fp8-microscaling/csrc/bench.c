#include "dot.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { E8M0 = 0, N = 131072, BLOCKS = N / 32, REPS = 128, TRIALS = 7 };
static uint8_t a[N], b[N], sa[BLOCKS], sb[BLOCKS];
static int64_t mant[BLOCKS], baseline_mant[BLOCKS];
static int16_t exp2s[BLOCKS], baseline_exp[BLOCKS];
static volatile uint64_t checksum;

static uint8_t next_byte(void)
{
    static uint32_t state = 0x14307c95;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (uint8_t)state;
}

static uint8_t finite_byte(int format)
{
    uint8_t v;
    do {
        v = next_byte();
    } while ((format == MX_E4M3 && (v & 127) == 127) || (format == E8M0 && v == 255));
    return v;
}

static void fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void run(int format, int isa)
{
    if (mx_dot(format, isa, N, a, sa, b, sb, mant, exp2s) != MX_OK)
        fail("Dot product failed");
}

static double measure(int format, int isa)
{
    run(format, isa);
    if (memcmp(mant, baseline_mant, sizeof mant) ||
        memcmp(exp2s, baseline_exp, sizeof exp2s))
        fail("Kernel differs from the scalar reference");

    double seconds[TRIALS];
    for (int trial = 0; trial < TRIALS; ++trial) {
        clock_t start = clock();
        for (int rep = 0; rep < REPS; ++rep) {
            run(format, isa);
            checksum += (uint64_t)mant[rep] + (uint64_t)exp2s[rep];
        }
        clock_t end = clock();
        if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start)
            fail("Cannot measure CPU time");
        double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
        int j = trial;
        while (j && seconds[j - 1] > elapsed) {
            seconds[j] = seconds[j - 1];
            --j;
        }
        seconds[j] = elapsed;
    }
    return seconds[TRIALS / 2];
}

int main(void)
{
    const char *names[] = { "scalar", "AVX2", "AVX-512F" };
    printf("Median of %d trials, %d calls x %d elements per trial, CPU time\n",
           TRIALS, REPS, N);
    for (int format = MX_E2M1; format <= MX_E4M3; format *= 2) {
        for (int i = 0; i < N; ++i) {
            a[i] = finite_byte(format);
            b[i] = finite_byte(format);
        }
        for (int i = 0; i < BLOCKS; ++i) {
            sa[i] = finite_byte(E8M0);
            sb[i] = finite_byte(E8M0);
        }
        if (mx_dot(format, MX_SCALAR, N, a, sa, b, sb,
                   baseline_mant, baseline_exp) != MX_OK)
            fail("Scalar baseline failed");

        double scalar_time = 0;
        for (int isa = MX_SCALAR; isa <= MX_AVX512F; ++isa) {
            printf("%s %-8s ", format == MX_E2M1 ? "MXFP4" : "MXFP8", names[isa]);
            if (!mx_supported(isa)) {
                puts("unavailable");
                continue;
            }
            double t = measure(format, isa);
            if (isa == MX_SCALAR)
                scalar_time = t;
            printf("%8.3f ms  %7.3f Gproducts/s  %6.2fx\n",
                   1e3 * t, 1e-9 * N * REPS / t, scalar_time / t);
        }
    }
    printf("Checksum %016" PRIx64 "\n", checksum);
    return EXIT_SUCCESS;
}
