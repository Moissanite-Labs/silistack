#ifndef LATTICE_H
#define LATTICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Is scale * code2 / 2 a closest scaled lattice point to numerators / denominator?
 * Both arrays contain n entries. Use n = 4 for D4 or n = 8 for E8. Magnitudes
 * of all entries are bounded by 10000. Scale and denominator are in [1, 10000].
 * Returns 0 for a nearest point (including ties), 1 for invalid inputs or
 * nonmembers, and 2 for a lattice point with a strictly better competitor.
 */
int lattice_check(size_t n, const int32_t *numerators, int32_t denominator,
                  int32_t scale, const int32_t *code2);

#ifdef __cplusplus
}
#endif
#endif
