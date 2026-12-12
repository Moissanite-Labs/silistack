#include <stdio.h>
#include <string.h>

int check_bits(int level, int full);
int mutate_bits(int level);
int bench_bits(int level);
int check_math(int level);
int mutate_math(int level);
int bench_math(int level);

static int supported(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) {
        return __builtin_cpu_supports("avx512f") ? 2 : 1;
    }
#endif
    return 0;
}

int main(int argc, char **argv)
{
    int level = supported();
    const char *name[] = {"scalar", "avx2", "avx512f"};
    const char *mode = argc == 1 ? "check" : argv[1];

    if (argc == 3) {
        int i = 0;
        while (i <= level && strcmp(name[i], argv[2]) != 0)
            ++i;
        if (i > level) {
            fputs("invalid or unsupported instruction set\n", stderr);
            return 2;
        }
        level = i;
    }
    if (argc > 3 || (strcmp(mode, "check") && strcmp(mode, "boundary")
                     && strcmp(mode, "mutate") && strcmp(mode, "bench"))) {
        fputs("usage: verify [check|boundary|mutate|bench] [scalar|avx2|avx512f]\n", stderr);
        return 2;
    }
    printf("native mode=%s through=%s\n", mode, name[level]);
    if (strcmp(mode, "bench") == 0)
        return bench_bits(level) || bench_math(level);
    if (strcmp(mode, "mutate") == 0)
        return mutate_bits(level) || mutate_math(level);
    return check_bits(level, strcmp(mode, "check") == 0) || check_math(level);
}
