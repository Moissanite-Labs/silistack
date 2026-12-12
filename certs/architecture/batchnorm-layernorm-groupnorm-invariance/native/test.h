#ifndef TEST_H
#define TEST_H

#include "norm.h"

enum { PATHS = 3 };
extern kernel *const paths[PATHS];
extern const char *const names[PATHS];

int benchmark(void);

#endif
