#include <stdio.h>
#include <string.h>
#include "bounds.h"
#include "kernel.h"
#include "online.h"
#include "rat.h"
#include "rotary.h"
#include "sha256.h"

enum { MAX_LINE=45056, MAX_FIELDS=2048 };

static bool parse(const char *p, const char *end, int64_t *f, size_t *n) {
    *n = 0;
    while (p < end) {
        if (*p++ != ' ' || p == end || *n == MAX_FIELDS) return false;
        bool minus = *p == '-';
        if (minus) ++p;
        if (p == end || *p < '0' || *p > '9') return false;
        if (*p == '0' && (minus || (p+1 != end && p[1]!=' '))) return false;
        uint64_t limit = (uint64_t)INT64_MAX + minus, value = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            unsigned u = (unsigned)(*p++ - '0');
            if (value > (limit-u)/10) return false;
            value = value*10 + u;
        }
        f[(*n)++] = value > INT64_MAX ? INT64_MIN :
                    (minus ? -(int64_t)value : (int64_t)value);
    }
    return *n>0;
}

static bool check(char tag, const int64_t *f, size_t n, bool scalar) {
    if (setjmp(arithmetic_error)) return false;
    switch (tag) {
    case 'A': case 'T': case 'X': return online_verify(tag,f,n);
    case 'E': return bounds_verify(f,n);
    case 'R': return rotary_verify(f,n);
    case 'K': return kernel_verify(f,n,scalar);
    default: return false;
    }
}

static char expected(size_t index) {
    if (index<13) return 'A';
    if (index<26) return 'T';
    if (index<29) return 'X';
    if (index<39) return 'R';
    if (index<62) return 'E';
    return index<68 ? 'K' : '\0';
}

static bool validate(FILE *in, bool corpus, bool scalar, char *hex) {
    Sha256 sha;
    sha_init(&sha);
    const char domain[] = "attention-exact-certs/v1\n";
    sha_update(&sha,domain,sizeof(domain)-1);
    char line[MAX_LINE];
    int64_t fields[MAX_FIELDS];
    size_t bytes = 0, total = 0, count;
    int ch;
    while ((ch=fgetc(in)) != EOF) {
        if (bytes == MAX_LINE || ch > 127 || !ch) return false;
        line[bytes++] = (char)ch;
        if (ch!='\n') continue;
        if (bytes<4 || (corpus && line[0]!=expected(total)) ||
            !parse(line+1,line+bytes-1,fields,&count) ||
            !check(line[0],fields,count,scalar)) return false;
        sha_update(&sha,"ok ",3);
        sha_update(&sha,line,bytes);
        ++total;
        bytes = 0;
    }
    if (ferror(in) || bytes || !total || (corpus && total!=68)) return false;
    sha_hex(&sha,hex);
    return !corpus || !strcmp(hex,"8b0a82d6656566e093683556efeda24eb375b8ef4d8977d664bcae7b80de5825");
}

int main(int argc, char **argv) {
    bool corpus = true, scalar = false;
    const char *path = NULL;
    for (int i=1; i<argc; ++i) {
        if (!strcmp(argv[i],"--records")) corpus = false;
        else if (!strcmp(argv[i],"--scalar")) scalar = true;
        else if (argc == 2 && !strcmp(argv[i],"--backend")) {
            puts(kernel_has_avx512() ? "avx512f" : "scalar");
            return 0;
        } else if (!path) path = argv[i];
        else return 2;
    }
    if (!path) {
        fputs("usage: verify [--scalar] [--records] FILE\n",stderr);
        return 2;
    }
    FILE *in = fopen(path,"rb");
    if (!in) { perror(path); return 2; }
    char hex[65];
    bool ok = validate(in,corpus,scalar,hex);
    if (fclose(in) || !ok) { fputs("rejected: invalid certificate stream\n",stderr); return 1; }
    puts(hex);
    return 0;
}
