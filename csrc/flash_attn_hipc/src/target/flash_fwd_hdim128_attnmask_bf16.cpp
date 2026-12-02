// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// Explicit instantiations for the attnmask BF16 forward kernels.

#include "../flash_fwd_launch_template.h"

// D128 specializes the gfx936/gfx938 plain-mask paths; the entry resolves mask mode.
template void run_mha_fwd_attnmask_gfx936_<BFloat16, 128, 128, false, true, false, false>(
        Flash_fwd_params_attnmask &params, hipStream_t stream);
template void run_mha_fwd_attnmask_gfx936_<BFloat16, 128, 128, true, true, false, false>(
        Flash_fwd_params_attnmask &params, hipStream_t stream);
template void run_mha_fwd_attnmask_gfx938_<BFloat16, 128, 128, false, true, false, false>(
        Flash_fwd_params_attnmask &params, hipStream_t stream);
template void run_mha_fwd_attnmask_gfx938_<BFloat16, 128, 128, true, true, false, false>(
        Flash_fwd_params_attnmask &params, hipStream_t stream);
template void run_mha_fwd_attnmask_<BFloat16, 128, 128>(
        Flash_fwd_params_attnmask &params, hipStream_t stream);
