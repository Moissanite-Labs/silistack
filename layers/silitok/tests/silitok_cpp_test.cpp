// SPDX-License-Identifier: Apache-2.0
#include "silitok_contract.h"

#include <array>
#include <cmath>
#include <cstdio>

int main() {
    int fails = 0;
    const SilitokTokenizerContract gemma4 = silitok_gemma4_contract();
    const std::array<uint32_t, 4> valid_toks{2u, 10u, 20u, 106u};
    const std::array<uint32_t, 3> no_bos{10u, 20u, 106u};
    if (silitok_validate_sequence(&gemma4, valid_toks.data(), valid_toks.size()) != SILITOK_OK) ++fails;
    if (silitok_validate_sequence(&gemma4, no_bos.data(), no_bos.size()) != SILITOK_ERR_MISSING_BOS) ++fails;

    SilitokPleLayout ple{};
    if (silitok_compute_ple_layout(262144u, 35u, 256u, 16u, 2u, 256u, &ple) != SILITOK_OK) ++fails;
    if (ple.table_bytes != 4697620480ULL || ple.total_stage_bytes != 573440ULL) ++fails;

    std::printf("{\"target\":\"silitok_cpp_test\",\"fails\":%d,\"stage_bytes\":%llu}\n",
                fails, static_cast<unsigned long long>(ple.total_stage_bytes));
    return fails == 0 ? 0 : 1;
}
