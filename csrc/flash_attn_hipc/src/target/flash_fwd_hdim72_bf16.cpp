// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// Physical D72, using the normal forward body and padded compute tiles.
#include "../flash_fwd_launch_template.h"

#if defined(BUILD_FA_FWD) && !defined(HEADDIM_128_ONLY) && !defined(HEADDIM_192_128_ONLY)
template<>
void run_mha_fwd_<BFloat16, 72, 72>(Flash_fwd_params &params, hipStream_t stream) {
    run_mha_fwd_hdim72<BFloat16>(params, stream);
}
#endif
