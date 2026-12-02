// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// Dedicated gfx936/gfx938 Q/K/V head-dim 16 backward instantiation.

#include "../flash_bwd_launch_template.h"

#if defined(BUILD_FA_BWD) \
        && !defined(HEADDIM_128_ONLY) \
        && !defined(HEADDIM_192_128_ONLY)
template<>
void run_mha_bwd_<BFloat16, 16, 16>(
        Flash_bwd_params &params, hipStream_t stream, const bool configure) {
    run_mha_bwd_hdim16<BFloat16>(params, stream, configure);
}
#endif
