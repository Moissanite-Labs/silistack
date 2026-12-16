#define _POSIX_C_SOURCE 200809L
#include "exact.h"
#include "sha256.h"
#include "scan.h"
#include "stability.h"
#include "kernel.h"

static void positives(void) {
    (void)kernel_bench;
    require(eq(rat(-14, -21), rat(2, 3)), "sign reduction");
    require(eq(add(rat(1, WIDE_MAX), rat(-1, WIDE_MAX)), ri(0)), "large cancellation");
    require(eq(mul(rat(WIDE_MAX, 2), rat(2, WIDE_MAX)), ri(1)), "cross cancellation");
    require(eq(divide(ri(-2), ri(-3)), rat(2, 3)), "quotient sign");
    require(kernel_exact_divide(-24, 3) == -3 && kernel_state(-2048) == -2048 &&
            kernel_state(2048) == 2048, "exact dyadic edge");
    Sha256 hash = sha_init();
    char hex[65];
    sha_update(&hash, "abc", 3);
    sha_hex(&hash, hex);
    require(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
            "SHA-256 known answer");
    require(eq(hippo(8), rat(650,22287)), "LegS witness");
    require(eq(tustin(8,10,1), rat(1,1770)), "Lyapunov witness");
    require(eq(euler(6,63), ri(-((Wide)1 << 63))), "Euler negative term");
    (void)lti(8,2);
    (void)affine(8,1,3,17);
    (void)ssd(8,2,17);
    require(kernel(256,64,17,0) == UINT64_C(4074669250027576789), "kernel witness");
}

int main(int argc, char **argv) {
    require(argc == 2, "one test name required");
    const char *name = argv[1];
    if (!strcmp(name, "ok")) positives();
    else if (!strcmp(name, "zero")) (void)rat(1,0);
    else if (!strcmp(name, "division")) (void)divide(ri(1),ri(0));
    else if (!strcmp(name, "minimum")) (void)ri(-WIDE_MAX - 1);
    else if (!strcmp(name, "sum")) (void)add(ri(WIDE_MAX),ri(1));
    else if (!strcmp(name, "product")) (void)mul(ri(WIDE_MAX),ri(-2));
    else if (!strcmp(name, "denominator")) (void)mul(rat(1,WIDE_MAX),rat(1,2));
    else if (!strcmp(name, "shift")) (void)kernel_exact_divide(1,63);
    else if (!strcmp(name, "lossy")) (void)kernel_exact_divide(3,1);
    else if (!strcmp(name, "state")) (void)kernel_state(2049);
    else if (!strcmp(name, "shape")) (void)kernel(256,63,17,0);
    else if (!strcmp(name, "map")) (void)kernel_map(105,1);
    else if (!strcmp(name, "junction"))
        (void)kernel_join((KernelMap){13,0,1}, (KernelMap){13,2,0});
    else if (!strcmp(name, "order")) (void)hippo(9);
    else if (!strcmp(name, "step")) (void)tustin(4,0,1);
    else if (!strcmp(name, "euler")) (void)euler(6,65);
    else if (!strcmp(name, "lti")) (void)lti(64,3);
    else if (!strcmp(name, "affine")) (void)affine(64,1,0,17);
    else if (!strcmp(name, "chunk")) (void)ssd(8,3,17);
    else if (!strcmp(name, "seed")) (void)ssd(8,4,-1);
    else fail("unknown boundary test");
    return 0;
}
