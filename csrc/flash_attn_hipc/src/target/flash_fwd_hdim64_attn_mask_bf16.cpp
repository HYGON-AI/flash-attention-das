// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Copyright (c) 2023, Tri Dao.
// Splitting the different head dimensions to different files to speed up compilation.

#include "../flash_fwd_launch_template.h"

template<>
void run_mha_fwd_attn_mask_<BFloat16, 64, 64>(Flash_fwd_params &params, hipStream_t stream) {
#ifdef BUILD_FA_FWD
    run_flash_fwd_attn_mask<BFloat16, 64>(params, stream);
#endif
}
