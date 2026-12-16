#include "cert.h"
#include "sha256.h"
#include <stdio.h>
#include <string.h>

/* Invoke a single operation so that rejected edges can be tested out of process. */
int main(int argc, char **argv)
{
    const wide half = (wide)1 << 126;
    const wide hi = half + (half - 1);
    const wide lo = -hi - 1;
    check(argc == 2, "missing probe");
    const char *op = argv[1];
    if (!strcmp(op, "sha")) {
        size_t sizes[] = {0,1,55,56,63,64,65,119,120,127,128,129,1000};
        unsigned char data[1000], digest[32];
        for (size_t i = 0; i < sizeof data; ++i)
            data[i] = (unsigned char)(31*i + 9);
        for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
            sha256 ctx;
            sha_init(&ctx);
            sha_update(&ctx, data, sizes[i]);
            sha_finish(&ctx, digest);
            for (size_t j = 0; j < sizeof digest; ++j)
                printf("%02x", (unsigned)digest[j]);
            putchar('\n');
        }
        return 0;
    }
    if (!strcmp(op, "add"))
        (void)add(hi, 1);
    else if (!strcmp(op, "sub"))
        (void)sub(lo, 1);
    else if (!strcmp(op, "mul"))
        (void)mul(half, 2);
    else if (!strcmp(op, "neg"))
        (void)mag(lo);
    else if (!strcmp(op, "valid"))
        check(add(half, half-1) == hi && sub(-hi, 1) == lo &&
              mul(-half, 2) == lo && mag(-hi) == hi, "valid edges");
    else
        return 2;
    puts("accepted");
    return 0;
}
