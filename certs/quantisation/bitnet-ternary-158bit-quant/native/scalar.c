#include "internal.h"

bool scalar_unpack(const uint8_t *packed, size_t k, int8_t *trits)
{
    if (!valid_row(packed, k, trits))
        return false;
    for (size_t j = 0; j < k; j += 5) {
        int code = packed[j / 5];
        if (code >= 243)
            return false;
        for (size_t t = 0; t < 5 && j + t < k; ++t, code /= 3)
            trits[j + t] = (int8_t)(code % 3 - 1);
    }
    return true;
}

bool scalar_gemv(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out)
{
    if (!valid_matrix(packed, rows, k, x, out))
        return false;
    for (size_t r = 0; r < rows; ++r) {
        int32_t sum = 0;
        for (size_t j = 0; j < k; j += 5) {
            unsigned code = *packed++;
            if (code >= 243)
                return false;
            for (size_t t = 0; t < 5 && j + t < k; ++t, code /= 3) {
                if (code % 3 == 0)
                    sum -= x[j + t];
                else if (code % 3 == 2)
                    sum += x[j + t];
            }
        }
        out[r] = sum;
    }
    return true;
}

bool scalar_lut4(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out)
{
    return lookup_rows(packed, rows, k, x, out, lut_sum);
}
