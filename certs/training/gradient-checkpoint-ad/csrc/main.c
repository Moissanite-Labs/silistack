#include "replay.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

/* Exercise both signs, non-integral inputs and the endpoints of the domain. */
static void fill(int64_t *p, int batch)
{
    for (int row = 0; row < 6; ++row) {
        for (int j = 0; j < batch; ++j) {
            int seed = ((j + 41*row)*997 % 131073) - 65536;
            int64_t x = seed*256;
            if (row == 0 || row == 2 || row == 5)
                x += x < 0 ? 29 : -23;
            if (j == row || j == 6 + row)
                x = (j == row ? 1 : -1)*(1 << 24);
            p[row*batch + j] = x;
        }
    }
}

static int choose(int n, int k)
{
    int value = 1;
    for (int i = 1; i <= k; ++i)
        value = value*(n-i+1)/i;
    return value;
}

/* Both pairings have a common factor of 256. Divide it out before
 * multiplying so even the largest legal seeds fit in a signed word. */
static int duality(int n, const int64_t *in, const int64_t *out)
{
    for (int j = 0; j < n; ++j) {
        int64_t lhs = (in[4*n+j]/256)*out[2*n+j] + in[5*n+j]*(out[3*n+j]/256);
        int64_t rhs = (out[4*n+j]/256)*in[2*n+j] + out[5*n+j]*(in[3*n+j]/256);
        if (lhs != rhs)
            return 0;
    }
    return 1;
}

static int selftest(void)
{
    enum { N = 17 };
    int64_t in[6*N], reference[6*N], out[6*N];
    int stats[4], cases = 0;

    fill(in, N);
    for (int len = 1; len <= AD_MAX_LENGTH; ++len) {
        if (ad_run(AD_SCALAR, len, 0, N, in, reference, stats) ||
            !duality(N, in, reference))
            return 1;
        for (int s = 0; s <= AD_MAX_SLOTS; ++s) {
            int t = 0;
            if (s) {
                while (choose(s+t, s) < len)
                    ++t;
            }
            int extra = s ? t*len - choose(s+t, s+1) : 0;
            for (int isa = AD_SCALAR; isa <= AD_AVX512F; ++isa) {
                if (!ad_supported(isa))
                    continue;
                if (ad_run(isa, len, s, N, in, out, stats) ||
                    memcmp(reference, out, sizeof(out)) ||
                    stats[0] != extra || stats[1] < 1 || stats[1] > (s ? s : len) ||
                    stats[2] != t || stats[3] != isa) {
                    fprintf(stderr, "mismatch length=%d slots=%d isa=%d\n", len, s, isa);
                    return 1;
                }
                ++cases;
            }
        }
    }

    memcpy(out, in, sizeof(in));
    if (ad_run(AD_AUTO, AD_MAX_LENGTH, 2, N, out, out, stats) ||
        memcmp(reference, out, sizeof(out)))
        return 1;
    in[N] = 1;
    if (ad_run(AD_SCALAR, 1, 1, N, in, out, stats) != AD_INVALID)
        return 1;
    in[N] = INT64_MIN;
    if (ad_run(AD_AUTO, 1, 0, N, in, out, stats) != AD_INVALID)
        return 1;
    printf("native cases=%d batch=%d exact, in-place and domain checks passed\n", cases, N);
    return 0;
}

/* End-to-end process CPU time. Count only original chain steps in the
 * numerator. Allocation, planning, replay, JVP and VJP are all timed. */
static double measure(int isa, int slots, int len, int n,
                      const int64_t *in, int64_t *out)
{
    enum { SAMPLES = 7 };
    double rates[SAMPLES];
    int stats[4];
    if (ad_run(isa, len, slots, n, in, out, stats) != AD_OK)
        return 0;
    for (int sample = 0; sample < SAMPLES; ++sample) {
        int reps = 0;
        clock_t start = clock(), stop;
        if (start == (clock_t)-1)
            return 0;
        do {
            if (ad_run(isa, len, slots, n, in, out, stats) != AD_OK)
                return 0;
            ++reps;
            stop = clock();
            if (stop == (clock_t)-1 || stop < start)
                return 0;
        } while (stop - start < CLOCKS_PER_SEC/40.0);
        double rate = (double)reps*n*len*CLOCKS_PER_SEC/(double)(stop - start)/1e6;
        int j = sample;
        while (j > 0 && rate < rates[j-1]) {
            rates[j] = rates[j-1];
            --j;
        }
        rates[j] = rate;
    }
    return rates[SAMPLES/2];
}

static int bench(void)
{
    enum { N = 1024, L = 128, S = 4 };
    const char *names[] = {"scalar", "AVX2", "AVX-512F"};
    int64_t in[6*N], out[6*N], reference[6*N];
    int stats[4];
    fill(in, N);
    if (ad_run(AD_SCALAR, L, 0, N, in, reference, stats))
        return 1;
    printf("length=%d batch=%d median of 7 CPU-time samples\n", L, N);
    puts("slots  ISA        million original lane-steps/s   vs scalar");
    for (int slots = 0; slots <= S; slots += S) {
        double base = 0;
        for (int isa = AD_SCALAR; isa <= AD_AVX512F; ++isa) {
            if (!ad_supported(isa))
                continue;
            double rate = measure(isa, slots, L, N, in, out);
            if (rate <= 0 || memcmp(out, reference, sizeof(out)))
                return 1;
            if (isa == AD_SCALAR)
                base = rate;
            printf("%5d  %-9s %29.2f   %9.2fx\n", slots, names[isa], rate, rate/base);
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 1)
        return selftest();
    if (argc == 2 && !strcmp(argv[1], "--bench"))
        return bench();
    fputs("usage: replay [--bench]\n", stderr);
    return 2;
}
