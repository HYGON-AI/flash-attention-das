// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "flash_fwd_launch_template.h"

template<>
void run_mha_fwd_<hytlass::float_e4m3_t, 256, false>(Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_hdim256_fp8<hytlass::float_e4m3_t,false>(params, stream);
}
