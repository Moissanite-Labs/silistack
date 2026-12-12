#include "engine.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct inputs cases[BLOCKS];
static struct outputs oracle[BLOCKS];

/* Product bounds for the accepted domain
   pn < 2^52, 6Kp(n-1) < 2^63, n*C*W <= 2^60 and 4p(n-1) < 2^54.
   3LW < 2^30, 3BLW < 2^46. Comparisons are all in [0, 2^63).
   Fixed-point sums have magnitude at most 2^62. Converting the four
   signed operands to residues modulo 2^64 preserves their exact sum
   in the unique two's complement encoding of that interval. */
static int in_domain(int field, intmax_t value)
{
    static const int64_t maximum[] = {
        (INT64_C(1) << 36) - 1, 65536, 256, UINT32_MAX, 4096, 65536, 65536, UINT32_MAX
    };
    int64_t limit = INT64_C(1) << 60;
    if (field < A)
        return value > 0 && value <= maximum[field];
    if (field < INPUTS)
        return value >= -limit && value <= limit;
    return value >= -INT64_MAX && value <= INT64_MAX;
}

static int parse(char *s, size_t row)
{
    const size_t block = row / BLOCK, lane = row % BLOCK;
    for (int field = 0; field < INPUTS + OUTPUTS; ++field) {
        char *end;
        const char *digits = s + (*s == '-');
        char separator = field + 1 == INPUTS + OUTPUTS ? '\n' : ' ';
        if (*digits < '0' || *digits > '9' ||
            (*digits == '0' && (s != digits || digits[1] != separator)))
            return 0;
        errno = 0;
        intmax_t value = strtoimax(s, &end, 10);
        if (errno || *end != separator || !in_domain(field, value))
            return 0;
        if (field < INPUTS)
            cases[block].col[field][lane] = (uint64_t)value;
        else
            oracle[block].col[field - INPUTS][lane] = (uint64_t)value;
        s = end + 1;
    }
    return 1;
}

static int read_rows(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 0;
    }
    for (size_t row = 0; row < ROWS; ++row) {
        char line[640];
        if (!fgets(line, sizeof line, f) || !parse(line, row)) {
            fprintf(stderr, "Invalid or missing row %zu\n", row + 1);
            fclose(f);
            return 0;
        }
    }
    int complete = fgetc(f) == EOF && !ferror(f);
    if (fclose(f) != 0 || !complete) {
        fputs("Extra data or input error\n", stderr);
        return 0;
    }
    return 1;
}

static size_t bits(uint64_t x)
{
    size_t count = 0;
    while (x) {
        x &= x - 1;
        ++count;
    }
    return count;
}

static int verify(const struct backend *list, size_t count)
{
    struct outputs actual[3];
    size_t oracle_bits = 0, pair_bits = 0;
    for (size_t block = 0; block < BLOCKS; ++block) {
        size_t size = used(block);
        for (size_t path = 0; path < count; ++path) {
            list[path].run(&cases[block], &actual[path], size, NO_FAULT);
            for (int field = 0; field < OUTPUTS; ++field) {
                for (size_t i = 0; i < size; ++i) {
                    uint64_t result = actual[path].col[field][i];
                    uint64_t delta = result ^ oracle[block].col[field][i];
                    if (delta && !oracle_bits)
                        fprintf(stderr, "%s mismatch at row %zu output %d\n",
                                list[path].name, block * BLOCK + i + 1, field + 1);
                    oracle_bits += bits(delta);
                    for (size_t other = 0; other < path; ++other)
                        pair_bits += bits(result ^ actual[other].col[field][i]);
                }
            }
        }
    }
    for (size_t path = 0; path < count; ++path)
        printf("%s ", list[path].name);
    printf("%d rows, %d bits/path, differing bits: oracle=%zu pairwise=%zu\n",
           ROWS, ROWS * OUTPUTS * 64, oracle_bits, pair_bits);
    return oracle_bits == 0 && pair_bits == 0;
}

static int mutate(const struct backend *list, size_t count)
{
    size_t killed = 0;
    struct outputs actual;
    for (size_t path = 0; path < count; ++path) {
        for (int field = 0; field < OUTPUTS; ++field) {
            uint64_t diff = 0;
            for (size_t block = 0; block < BLOCKS; ++block) {
                size_t size = used(block);
                list[path].run(&cases[block], &actual, size, (enum output)field);
                for (size_t i = 0; i < size; ++i)
                    diff |= actual.col[field][i] ^ oracle[block].col[field][i];
            }
            if (diff)
                ++killed;
            else
                fprintf(stderr, "Survived: %s output %d\n", list[path].name, field + 1);
        }
    }
    printf("Native formula mutations killed: %zu/%zu (%d per path)\n",
           killed, count * OUTPUTS, OUTPUTS);
    return killed == count * OUTPUTS;
}

int main(int argc, char **argv)
{
    int faults = argc == 3 && strcmp(argv[1], "--mutate") == 0;
    int bench = argc == 3 && strcmp(argv[1], "--bench") == 0;
    if (argc != 2 && !faults && !bench) {
        fputs("Expected [--mutate | --bench] fixture\n", stderr);
        return EXIT_FAILURE;
    }
    struct backend list[3];
    size_t count = available(list);
    if (!read_rows(argv[argc - 1]) || !verify(list, count))
        return EXIT_FAILURE;
    if (faults && !mutate(list, count))
        return EXIT_FAILURE;
    if (bench && !benchmark(list, count, cases))
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
