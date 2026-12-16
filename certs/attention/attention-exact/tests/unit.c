#include "rat.h"
#include "sha256.h"
#include <stdio.h>
#include <string.h>

static bool vector(const char *text, const char *expected) {
    Sha256 sha;
    char hex[65];
    sha_init(&sha);
    for (; *text; ++text) sha_update(&sha, text, 1);
    sha_hex(&sha, hex);
    return !strcmp(hex, expected);
}

static bool rejects(unsigned op) {
    if (setjmp(arithmetic_error)) return true;
    Rat hi = rat((I)1<<126,1);
    switch (op) {
    case 0: (void)rat(1,0); break;
    case 1: (void)divq(hi,rat(0,1)); break;
    case 2: (void)add(hi,hi); break;
    case 3: (void)mul(hi,rat(2,1)); break;
    case 4: (void)cmp(hi,rat(1,2)); break;
    case 5: (void)add(neg(hi),neg(hi)); break;
    }
    return false;
}

int main(void) {
    if (!vector("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") ||
        !vector("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") ||
        !vector("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"))
        return 1;
    for (unsigned op=0; op<6; ++op) if (!rejects(op)) return 1;
    if (setjmp(arithmetic_error)) return 1;
    I big = (I)1<<126;
    if (!eq(mul(rat(big,3),rat(3,-big)),rat(-1,1)) ||
        !eq(add(rat(1,big),rat(1,big)),rat(1,big/2))) return 1;
    puts("C arithmetic=8 SHA-256=3");
    return 0;
}
