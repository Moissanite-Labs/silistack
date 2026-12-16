#include "rat.h"

/* The score kernel returns integer numerators. Check the common denominator
 * and reduced rational claims without any floating-point conversion. */
int check_scaled(size_t length, const Rat *data, size_t count) {
    if (!data || !length || length > 16777216 || count != 2*length + 1)
        return 0;
    Rat divisor = data[0];
    if (divisor.d != 1 || divisor.n <= 0) return 0;
    for (size_t t = 1; t <= length; ++t) {
        Rat value = data[t];
        if (value.d != 1 || !eq(rat(value.n, divisor.n), data[length + t])) return 0;
    }
    return 1;
}
