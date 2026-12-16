/* An independent C11 verifier for the complete ordered certificate stream. */
#include "records.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *input;
static size_t count;
static char line[1024];
static size_t used;

void require(int ok, const char *reason) {
    if (!ok) {
        fprintf(stderr, "record %zu failed (%s)\n", count + 1, reason);
        exit(EXIT_FAILURE);
    }
}

void field(z x) {
    int n = snprintf(line + used, sizeof line - used, "%s%" PRId64, used ? " " : "", x);
    require(n > 0 && (size_t)n < sizeof line - used, "line overflow");
    used += (size_t)n;
}

void begin(z tag) {
    used = 0;
    field(tag);
}

void rational(z numerator, z denominator) {
    require(denominator > 0, "nonpositive denominator");
    z a = numerator < 0 ? -numerator : numerator;
    z b = denominator;
    while (b) {
        z r = a % b;
        a = b;
        b = r;
    }
    field(numerator / a);
    field(denominator / a);
}

void finish(void) {
    line[used++] = '\n';
    if (input) {
        char buf[sizeof line];
        require(fread(buf, 1, used, input) == used && !memcmp(line, buf, used),
                "noncanonical or incorrect data");
    } else {
        require(fwrite(line, 1, used, stdout) == used, "output failure");
    }
    count++;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fputs("usage: verify FILE | --emit\n", stderr);
        return 2;
    }
    if (strcmp(argv[1], "--emit") != 0) {
        input = fopen(argv[1], "rb");
        if (!input) {
            perror("open");
            return 2;
        }
    }
    polar_cases();
    rounding_cases();
    product_cases();
    momentum_cases();
    sign_cases();
    if (input) {
        require(fgetc(input) == EOF && !ferror(input), "trailing data or read error");
        require(fclose(input) == 0, "close failure");
        printf("C11 verified %zu records\n", count);
    }
    return fflush(stdout) == 0 ? 0 : 2;
}
