// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// Dedicated gfx936/gfx938 Q/K/V head-dim 16 forward instantiation.

#include "../flash_fwd_launch_template.h"

#if defined(BUILD_FA_FWD) \
        && !defined(HEADDIM_128_ONLY) \
        && !defined(HEADDIM_192_128_ONLY)
template<>
void run_mha_fwd_<BFloat16, 16, 16>(
        Flash_fwd_params &params, hipStream_t stream) {
    run_mha_fwd_hdim16<BFloat16>(params, stream);
}
#endif
