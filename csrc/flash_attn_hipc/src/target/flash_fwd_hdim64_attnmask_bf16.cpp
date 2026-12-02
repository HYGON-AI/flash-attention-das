// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// Explicit instantiations for the attnmask f16 forward kernels.

#include "../flash_fwd_launch_template.h"

// Mask mode and causal dispatch are resolved by run_mha_fwd_attnmask_.
template void run_mha_fwd_attnmask_<BFloat16, 64, 64>(
        Flash_fwd_params_attnmask &params, hipStream_t stream);
