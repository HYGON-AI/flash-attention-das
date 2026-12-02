// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// Explicit instantiations for the attnmask BF16 forward kernels.

#include "../flash_fwd_launch_template.h"

// Mask mode and causal dispatch are resolved by run_mha_fwd_attnmask_.
template void run_mha_fwd_attnmask_<BFloat16, 32, 32>(
        Flash_fwd_params_attnmask &params, hipStream_t stream);

void run_mha_fwd_attnmask_strided_bf16(Flash_fwd_params_attnmask& params,
                                     hipStream_t stream, bool use_additive) {
    if (use_additive) {
        run_mha_fwd_attnmask_strided_<BFloat16, true, /*AddressVectorize=*/false>(params, stream);
    } else {
        run_mha_fwd_attnmask_strided_<BFloat16, false, /*AddressVectorize=*/true>(params, stream);
    }
}
