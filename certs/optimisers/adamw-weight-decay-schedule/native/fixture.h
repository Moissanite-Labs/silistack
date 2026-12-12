#ifndef FIXTURE_H
#define FIXTURE_H

#include "engine.h"

enum { ROWS = 37 };
void read_fixture(const char *path, Batch *x, Result *expected);
size_t parser_tests(void);

#endif
