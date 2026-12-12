#ifndef ATTENTION_RAT_H
#define ATTENTION_RAT_H
#include <stdbool.h>
#include <setjmp.h>

typedef __int128 I;
typedef struct { I n, d; } Rat;
/* The verifier is single-threaded. Any arithmetic error rejects the record. */
extern jmp_buf arithmetic_error;
Rat rat(I n, I d);
Rat add(Rat a, Rat b);
Rat sub(Rat a, Rat b);
Rat mul(Rat a, Rat b);
Rat divq(Rat a, Rat b);
Rat neg(Rat a);
Rat absq(Rat a);
int cmp(Rat a, Rat b);
bool eq(Rat a, Rat b);
#endif
