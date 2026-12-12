#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int load(const char *path, Suite *suite)
{
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return 0;
    int ok = 0;
    if (fseek(fp, 0, SEEK_END) == 0) {
        long size = ftell(fp);
        if (size > 0 && size <= 128 * 1024 * 1024 && fseek(fp, 0, SEEK_SET) == 0) {
            char *data = malloc((size_t)size + 1);
            if (data && fread(data, 1, (size_t)size, fp) == (size_t)size
                && !memchr(data, 0, (size_t)size)) {
                data[size] = '\0';
                ok = decode(data, suite);
            }
            free(data);
        }
    }
    fclose(fp);
    return ok;
}

/* CPU time for repeated calls on the entire packed corpus. Timing excludes
   file input, structural validation, packing, and differential comparison. */
static volatile uint64_t sink;

static double timing(const Suite *suite, const Kernel *kernel, int gradients)
{
    enum { RUNS = 7 };
    double times[RUNS];
    size_t units = gradients ? suite->gradients : suite->events;
    size_t reps = (gradients ? 10000000 : 2000000) / units + 1;
    for (size_t run = 0; run < RUNS; ++run) {
        uint64_t check = 0;
        clock_t begin = clock();
        for (size_t rep = 0; rep < reps; ++rep)
            for (size_t i = 0; i < suite->count; ++i) {
                const Job *job = suite->jobs + i;
                if (gradients) {
                    Sums s = kernel->gradient(job);
                    check += (uint64_t)s.ordered + (uint64_t)s.natural;
                } else {
                    for (size_t j = 0; j < job->tiles; ++j) {
                        Report r;
                        kernel->schedule(job, job->tile + j, &r);
                        check += (uint64_t)r.peak[0] + (uint64_t)r.invalid[0];
                    }
                }
            }
        clock_t finish = clock();
        sink = check;
        if (begin == (clock_t)-1 || finish <= begin)
            return 0;
        double ns = 1e9 * (double)(finish - begin) / CLOCKS_PER_SEC / (units * reps);
        size_t j = run;
        while (j > 0 && times[j - 1] > ns) {
            times[j] = times[j - 1];
            --j;
        }
        times[j] = ns;
    }
    return times[RUNS / 2];
}

static int benchmark(const Suite *suite, const Kernel kernels[], size_t n)
{
    for (int grad = 0; grad <= 1; ++grad) {
        double base = 0;
        for (size_t i = 0; i < n; ++i) {
            double ns = timing(suite, kernels + i, grad);
            if (ns <= 0)
                return 0;
            if (i == 0)
                base = ns;
            printf("%s %s %.3f ns/%s %.2fx\n", grad ? "gradient" : "schedule",
                   kernels[i].name, ns, grad ? "pair" : "event", base / ns);
        }
    }
    return 1;
}

static int execute(const Suite *suite, int bench)
{
    Kernel kernels[3];
    size_t n = dispatch(kernels);
    for (size_t i = 0; i < suite->count; ++i) {
        enum Verdict verdict = verify(suite->jobs + i, kernels, n);
        if (verdict != VALID) {
            fprintf(stderr, "case %zu failed (%s)\n", i + 1,
                    verdict == MISMATCH ? "backend mismatch" : "invalid certificate");
            return 0;
        }
    }
    size_t killed = mutations(kernels, n);
    if (!killed) {
        fprintf(stderr, "mutation tests failed\n");
        return 0;
    }
    printf("native cases=%zu events=%zu gradient_pairs=%zu mutations=%zu backends=",
           suite->count, suite->events, suite->gradients, killed);
    for (size_t i = 0; i < n; ++i)
        printf("%s%s", i ? "," : "", kernels[i].name);
    printf(" differing_bits=%s\n", n > 1 ? "0" : "n/a");
    return !bench || benchmark(suite, kernels, n);
}

int main(int argc, char **argv)
{
    if (argc != 3 || (strcmp(argv[1], "check") && strcmp(argv[1], "bench"))) {
        fprintf(stderr, "usage: engine check|bench FILE\n");
        return EXIT_FAILURE;
    }
    Suite suite = {0};
    if (!load(argv[2], &suite)) {
        fprintf(stderr, "cannot read or decode schedule corpus\n");
        return EXIT_FAILURE;
    }
    int ok = execute(&suite, !strcmp(argv[1], "bench"));
    release(&suite);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
