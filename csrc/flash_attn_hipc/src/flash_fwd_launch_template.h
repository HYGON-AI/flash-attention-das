// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "flash_fwd_launch_template_pa.h"
#include "flash_singleton.h"
#include "fwd/causal_pair_grid.h"
#include "varlen_tile_map.h"


template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local,
         bool Is_even_MN, bool Return_softmax, bool Has_alibi, bool Is_GQA,
         int Layout, bool CompactVarlen = false,
         int PhysicalHeadDim=Kernel_traits::kHeadDim,
         int PhysicalHeadDimV=Kernel_traits::kHeadDimVSplit>
__global__ void __launch_bounds__(256, 1) flash_fwd_kernel(Flash_fwd_params params) {
    static_assert(!(Is_causal && Is_local));  // If Is_local is true, Is_causal should be false
    flash::compute_attn<Kernel_traits, /*Is_training*/true, Is_dropout, Is_causal,
        Is_local, Is_even_MN, Return_softmax, Has_alibi, Is_GQA, Layout,
        Flash_fwd_params, CompactVarlen, PhysicalHeadDim, PhysicalHeadDimV>(params);
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Return_softmax, bool Has_alibi, bool Is_GQA, int Layout>
__global__ void __launch_bounds__(256, 1) flash_fwd_hdim16_kernel(Flash_fwd_params params) {
    static_assert(!(Is_causal && Is_local));
    flash::compute_attn_hdim16<Kernel_traits, true, Is_dropout, Is_causal, Is_local, Is_even_MN, Return_softmax, Has_alibi, Is_GQA, Layout>(params);
}


template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Has_alibi, bool Is_GQA, bool USE_BSHD_LAYOUT>
__global__ void __launch_bounds__(256, 1) flash_fwd_padding_mask_kernel(Flash_fwd_params params) {
    flash::compute_attn_padding_mask<Kernel_traits, /*Is_training*/true, Is_dropout, Is_causal, Is_local, Is_even_MN, Is_even_K, Return_softmax, Has_alibi, Is_GQA, USE_BSHD_LAYOUT>(params);
}


template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Has_alibi, bool Is_GQA, bool USE_BSHD_LAYOUT>
__global__ void __launch_bounds__(256, 1) flash_fwd_attn_mask_kernel(Flash_fwd_params params) {
    flash::compute_attn_attn_mask<Kernel_traits, /*Is_training*/true, Is_dropout, Is_causal, Is_local, Is_even_MN, Is_even_K, Return_softmax, Has_alibi, Is_GQA, USE_BSHD_LAYOUT>(params);
}

template<typename Kernel_traits>
constexpr int flash_fwd_gfx938_min_blocks_per_cu() {
    return ( Kernel_traits::kHeadDim == 128 && Kernel_traits::kHeadDimV == 128 ? 4 : 1);
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_K, bool Is_Varlen, bool Needs_extra_mask, bool Return_softmax, bool Has_alibi, int Layout>
__global__ void __launch_bounds__(256, flash_fwd_gfx938_min_blocks_per_cu<Kernel_traits>()) flash_fwd_kernel_gfx938(Flash_fwd_params params) {
    static_assert(!(Is_causal && Is_local));  // If Is_local is true, Is_causal should be false
    flash::compute_attn_gfx938<Kernel_traits, true, Is_dropout, Is_causal, Is_local, Is_even_MN, Is_even_K, Is_Varlen, Needs_extra_mask, Return_softmax, Has_alibi, Layout>(params);
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_K, bool Is_Varlen, bool Needs_extra_mask, bool Return_softmax, bool Has_alibi, bool Is_GQA, int Layout, bool D192MFirst>
__global__ void __launch_bounds__(256, 1) flash_fp8_fwd_kernel_gfx938(
    Flash_fwd_params params) {
    static_assert(!(Is_causal && Is_local));  // If Is_local is true, Is_causal should be false
    flash::compute_fp8_attn_gfx938<Kernel_traits, true, Is_dropout, Is_causal, Is_local, Is_even_MN, Is_even_K, Is_Varlen, Needs_extra_mask, Return_softmax, Has_alibi, Is_GQA, Layout, D192MFirst>(params);
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_K, bool Is_Varlen, bool Needs_extra_mask, bool Return_softmax, bool Has_alibi, bool Is_GQA, int Layout>
__global__ void __launch_bounds__(256, 1) flash_fp8_fwd_kernel_gfx92a(Flash_fwd_params params) {
    static_assert(!(Is_causal && Is_local));
    flash::compute_fp8_attn_gfx92a<Kernel_traits, true, Is_dropout, Is_causal, Is_local, Is_even_MN, Is_even_K, Is_Varlen, Needs_extra_mask, Return_softmax, Has_alibi, Is_GQA, Layout>(params);
}

template<typename Kernel_traits,bool Is_Lpt, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_K, bool Is_Varlen, bool Return_softmax, bool Has_alibi, int Layout>
__global__ void __launch_bounds__(256, 1) flash_fwd_kernel_gfx92a(Flash_fwd_params params) {
    static_assert(!(Is_causal && Is_local));
    flash::compute_attn_gfx92a<Kernel_traits, true, Is_Lpt, Is_dropout, Is_causal, Is_local, Is_even_MN, Is_even_K, Is_Varlen, Return_softmax, Has_alibi, Layout>(params);
}


template<typename Kernel_traits, bool Is_dropout, bool Is_causal,
         int PhysicalHeadDim=Kernel_traits::kHeadDim,
         int PhysicalHeadDimV=Kernel_traits::kHeadDimVSplit>
void run_flash_fwd(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance    = DeviceProperties<Kernel_traits, FAFUNC::FORWARD>::GetInstance();
    params.cu_count   = instance.cu_count;
    size_t smem_size  = instance.lds_size;
    const bool is_gqa = params.h != params.h_k;
    const bool is_swa = ((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal);
    int num_m_block;
    num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h * Kernel_traits::SplitD, params.b);
    if (Is_causal) {
        const int hgrid = params.h * Kernel_traits::SplitD;
        // gfx936 pairing is calibrated for 128x128 tiles; other tiles keep LPT.
        constexpr bool kPairTile = (Kernel_traits::kBlockM == 128 && Kernel_traits::kBlockN == 128);
        // Select at runtime so host grids match device mappings.
        if (getArch() == 936) {
            if constexpr (kPairTile) {
                if (!is_gqa) {
                    const int m_eff = (params.seqlen_q + Kernel_traits::kBlockM / 2) / Kernel_traits::kBlockM;
                    const CausalPairPlan plan = causal_pair_grid_enabled_gfx936(
                        kCausalPairCfg936_128x128, params.h, hgrid, params.h_k, params.b,
                        num_m_block, m_eff, params.cu_count, 3);
                    if (plan.use_pair) {
                        grid = dim3((unsigned)(plan.n_pair + plan.dissolve_pairs), 1, 1);
                    } else {
                        grid = dim3(hgrid, params.b, num_m_block);
                    }
                } else {
                    grid = dim3(hgrid, params.b, num_m_block);
                }
            } else {
                grid = dim3(hgrid, params.b, num_m_block);
            }
        } else if (is_gqa/*Do_lpt*/) {
            grid = dim3(hgrid, params.b, num_m_block);
        } else {
            grid.x = (params.seqlen_q + 2 * Kernel_traits::kBlockM - 1) / (2 * Kernel_traits::kBlockM);
        }
    }

    const bool compact_varlen = (getArch() == 936 || getArch() == 938) &&
        flash::use_compact_varlen_fwd_grid<Kernel_traits::kBlockM>(params);
    if (compact_varlen) {
        grid = dim3(
            flash::compact_varlen_tile_count<Kernel_traits::kBlockM>(params.total_q, params.b),
            params.h * Kernel_traits::SplitD, 1);
    }

    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool return_softmax = params.p_ptr != nullptr;
    const bool has_alibi = (params.alibi_slopes_ptr not_eq nullptr);

    BOOL_SWITCH(compact_varlen, CompactVarlen, [&] {
#ifdef BUILD_ASM
        constexpr bool Has_Alibi = false;
        BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
            BOOL_SWITCH(is_gqa, Is_GQA, [&] {
                constexpr int IsEvenKConst = true; // not used yet
                BOOL_SWITCH(is_swa, Is_local, [&] {
                    if constexpr (Is_dropout) {
                        BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                            LAYOUT_SWITCH(params.layout, [&]{
                                auto kernel = &flash_fwd_kernel<Kernel_traits, Is_dropout, Is_causal, Is_local&&!Is_causal, IsEvenMNConst && IsEvenKConst && !Is_local && Kernel_traits::kHeadDim <= 256, ReturnSoftmaxConst, Has_Alibi, Is_GQA, Layout, CompactVarlen, PhysicalHeadDim, PhysicalHeadDimV>;
                                kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            });
                        });
                    } else {
                        constexpr bool ReturnSoftmaxConst = false;
                        LAYOUT_SWITCH(params.layout, [&]{
                            auto kernel = &flash_fwd_kernel<Kernel_traits, Is_dropout, Is_causal, Is_local&&!Is_causal, IsEvenMNConst && IsEvenKConst && !Is_local && Kernel_traits::kHeadDim <= 256, ReturnSoftmaxConst, Has_Alibi, Is_GQA, Layout, CompactVarlen, PhysicalHeadDim, PhysicalHeadDimV>;
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                        });
                    }
                });
            });
        });
#else
        BOOL_SWITCH(has_alibi, Has_Alibi, [&]{
            BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
                BOOL_SWITCH(is_gqa, Is_GQA, [&] {
                    constexpr int IsEvenKConst = true; // not used yet
                    BOOL_SWITCH(is_swa, Is_local, [&] {
                        LAYOUT_SWITCH(params.layout, [&]{
                            auto launch = [&](auto return_softmax_const) {
                                constexpr bool ReturnSoftmaxConst = decltype(return_softmax_const)::value;
                                auto kernel = &flash_fwd_kernel<Kernel_traits, Is_dropout, Is_causal, Is_local&&!Is_causal, IsEvenMNConst && IsEvenKConst && !Is_local && Kernel_traits::kHeadDim <= 256, ReturnSoftmaxConst, Has_Alibi, Is_GQA, Layout, CompactVarlen, PhysicalHeadDim, PhysicalHeadDimV>;
                                if (smem_size >= 64 * 1024) {
                                    HIP_CHECK(hipFuncSetAttribute(
                                        (const void*)(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, smem_size));
                                }
                                kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            };
                            if constexpr (Is_dropout) {
                                BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                                    launch(std::integral_constant<bool, ReturnSoftmaxConst>{});
                                });
                            } else {
                                launch(std::false_type{});
                            }
                        });
                    });
                });
            });
        });
#endif // end of BUILD_ASM
    });
}


template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_gfx938(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance    = DeviceProperties<Kernel_traits, FAFUNC::FORWARD, true/*MLS_Enabled*/>::GetInstance();
    params.cu_count   = instance.cu_count;
    size_t smem_size  = instance.lds_size;
    const bool is_gqa = params.h != params.h_k;
    const bool is_swa = ((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal);

    int num_m_block   = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h * Kernel_traits::SplitD, params.b);
    if constexpr (Is_causal/*LPT*/) {
        grid = dim3(params.h * Kernel_traits::SplitD, params.b, num_m_block);
    }

    const bool is_varlen  = params.cu_seqlens_q != nullptr && params.cu_seqlens_k != nullptr;
    const bool is_even_MN = !is_varlen && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool return_softmax = params.p_ptr != nullptr;
    const bool has_alibi = (params.alibi_slopes_ptr not_eq nullptr);
    const bool needs_extra_mask = !is_even_MN && (!is_varlen || params.cu_seqlens_q != params.cu_seqlens_k);

    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        BOOL_SWITCH(is_varlen, Is_Varlen, [&] { // duplicate instantiation
            constexpr int IsEvenKConst = true; // not used yet
            BOOL_SWITCH(is_swa, Is_local, [&] {
                BOOL_SWITCH(has_alibi, Has_Alibi, [&]{
                    LAYOUT_SWITCH(params.layout, [&]{
                        auto launch = [&](auto return_softmax_const) {
                            constexpr bool ReturnSoftmaxConst = decltype(return_softmax_const)::value;
                            BOOL_SWITCH(needs_extra_mask, NeedsExtraMaskConst, [&] {
                                auto kernel = &flash_fwd_kernel_gfx938<Kernel_traits, Is_dropout, Is_causal, Is_local&&!Is_causal, IsEvenMNConst && IsEvenKConst && !Is_local && Kernel_traits::kHeadDim <= 256, true/*Is_even_K*/, Is_Varlen, NeedsExtraMaskConst, ReturnSoftmaxConst, Has_Alibi, Layout>;
                                kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            });
                        };
                        if constexpr (Is_dropout) {
                            BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                                launch(std::integral_constant<bool, ReturnSoftmaxConst>{});
                            });
                        } else {
                            launch(std::false_type{});
                        }
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_hdim16(Flash_fwd_params &params, hipStream_t stream) {
    constexpr size_t q_smem_size = Kernel_traits::kBlockM * Kernel_traits::kHeadDim * sizeof(typename Kernel_traits::Element);
    constexpr size_t v_smem_size = Kernel_traits::kBlockN * Kernel_traits::kHeadDimV * sizeof(typename Kernel_traits::Element);
    constexpr size_t k_smem_size = Kernel_traits::kBlockN * Kernel_traits::kHeadDim * sizeof(typename Kernel_traits::Element);
    constexpr size_t base_smem_size = std::max(q_smem_size, v_smem_size + k_smem_size);
    size_t smem_size = base_smem_size;
    const bool is_gqa = params.h != params.h_k;
    const bool is_swa = ((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal);

    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h * Kernel_traits::SplitD, params.b);
    if constexpr (Is_causal) {
        if (is_gqa) {
            grid = dim3(params.h * Kernel_traits::SplitD, params.b, num_m_block);
        } else {
            grid.x = (params.seqlen_q + 2 * Kernel_traits::kBlockM - 1) / (2 * Kernel_traits::kBlockM);
        }
    }

    const bool is_even_MN = params.cu_seqlens_q == nullptr
        && params.cu_seqlens_k == nullptr
        && params.seqlen_k % Kernel_traits::kBlockN == 0
        && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool return_softmax = params.p_ptr != nullptr;
    const bool has_alibi = params.alibi_slopes_ptr != nullptr;

    BOOL_SWITCH(has_alibi, Has_Alibi, [&] {
        BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
            BOOL_SWITCH(is_gqa, Is_GQA, [&] {
                BOOL_SWITCH(is_swa, Is_local, [&] {
                    LAYOUT_SWITCH(params.layout, [&] {
                        auto launch = [&](auto return_softmax_const) {
                            constexpr bool ReturnSoftmaxConst =
                                decltype(return_softmax_const)::value;
                            auto kernel = &flash_fwd_hdim16_kernel<Kernel_traits, Is_dropout, Is_causal, Is_local && !Is_causal, IsEvenMNConst && !Is_local, ReturnSoftmaxConst, Has_Alibi, Is_GQA, Layout>;
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                        };
                        if constexpr (Is_dropout) {
                            BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                                launch(std::integral_constant<bool, ReturnSoftmaxConst>{});
                            });
                        } else {
                            launch(std::false_type{});
                        }
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fp8_fwd_gfx938(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance    = DeviceProperties<Kernel_traits, FAFUNC::FORWARD, true/*MLS_Enabled*/>::GetInstance();
    params.cu_count   = instance.cu_count;
    // D192 MLS uses two overlapping 128-column requests in a 256-column
    // physical LDS layout; allocate that footprint rather than 192 columns.
    constexpr int kMlsLdsHeadDim = Kernel_traits::kHeadDim == 192
        ? 256 : Kernel_traits::kHeadDim;
    const size_t smem_size = Kernel_traits::kNWarps * 32 * kMlsLdsHeadDim
        * sizeof(typename Kernel_traits::Element_k);
    const bool is_gqa = params.h != params.h_k;
    const bool is_swa = ((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal);
    const bool is_varlen = params.cu_seqlens_q != nullptr && params.cu_seqlens_k != nullptr;

    int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h * Kernel_traits::SplitD, params.b);
    const bool use_d192_m_first = Is_causal
        && !is_gqa
        && Kernel_traits::kHeadDim == 192
        && Kernel_traits::kHeadDimV == 192
        && params.h >= 4
        && params.k_row_stride > Kernel_traits::kHeadDim
        && params.seqlen_q >= 65536;
    if (Is_causal) {
        if (is_gqa
            || ((Kernel_traits::kHeadDim == 192 && Kernel_traits::kHeadDimV == 192)
                && !use_d192_m_first)
            || (is_varlen
                && Kernel_traits::kHeadDim == 256
                && Kernel_traits::kHeadDimV == 256)) {
            grid = dim3(params.h * Kernel_traits::SplitD, params.b, num_m_block);
        } else if constexpr (Kernel_traits::kHeadDim <= 128) {
            // D128 keeps paired rowblocks for triangular load balance.  D256
            // uses one rowblock per CTA to keep the large accumulator live once.
            grid.x = (params.seqlen_q + 2 * Kernel_traits::kBlockM - 1) / (2 * Kernel_traits::kBlockM);
        }
    }

    const bool is_even_MN = params.seqlen_k % Kernel_traits::kBlockN == 0
        && params.seqlen_q % Kernel_traits::kBlockM == 0
        && (!is_varlen || params.b == 1);
    const bool has_alibi = (params.alibi_slopes_ptr not_eq nullptr);
    const bool needs_extra_mask = is_varlen
        ? params.cu_seqlens_q != params.cu_seqlens_k
        : !is_even_MN;

    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        BOOL_SWITCH(is_varlen, Is_Varlen, [&] {
            BOOL_SWITCH(is_gqa, Is_GQA, [&] {
                constexpr int IsEvenKConst = true;
                BOOL_SWITCH(is_swa, Is_local, [&] {
                    BOOL_SWITCH(has_alibi, Has_Alibi, [&]{
                        // fwd_base always returns softmax_lse.  FP8 fixed-length
                        // kernels must therefore compute and store LSE even when
                        // dropout softmax probabilities are not requested.
                        constexpr bool StoreLSEConst = true;
                        LAYOUT_SWITCH(params.layout, [&]{
                            BOOL_SWITCH(needs_extra_mask, NeedsExtraMaskConst, [&] {
                                auto launch_kernel = [&](auto d192_m_first) {
                                    constexpr bool D192MFirst = decltype(d192_m_first)::value;
                                    auto kernel = &flash_fp8_fwd_kernel_gfx938<Kernel_traits, Is_dropout, Is_causal, Is_local&&!Is_causal, IsEvenMNConst && IsEvenKConst && !Is_local && Kernel_traits::kHeadDim <= 256, true/*Is_even_K*/, Is_Varlen, NeedsExtraMaskConst, StoreLSEConst, Has_Alibi, Is_GQA, Layout, D192MFirst>;
                                    kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                                };
                                if constexpr (Is_causal
                                              && !Is_GQA
                                              && Kernel_traits::kHeadDim == 192
                                              && Kernel_traits::kHeadDimV == 192) {
                                    if (use_d192_m_first) {
                                        launch_kernel(std::true_type{});
                                    } else {
                                        launch_kernel(std::false_type{});
                                    }
                                } else {
                                    launch_kernel(std::false_type{});
                                }
                            });
                        });
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fp8_fwd_gfx92a(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance    = DeviceProperties<Kernel_traits, FAFUNC::FORWARD, true/*MLS_Enabled*/>::GetInstance();
    // D256: K full tile 在 0..16KB, V full tile 在 16..32KB; Q 在 K0 prefetch 前复用 K 区域.
    constexpr size_t smem_size = 32 * 1024;
    params.cu_count   = instance.cu_count;
    const bool is_gqa = params.h != params.h_k;
    const bool is_swa = ((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal);

    int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h * Kernel_traits::SplitD, params.b);
    if (Is_causal) {
        if (is_gqa) {
            grid = dim3(params.h * Kernel_traits::SplitD, params.b, num_m_block);
        } else {
            grid.x = (params.seqlen_q + 2 * Kernel_traits::kBlockM - 1) / (2 * Kernel_traits::kBlockM);
        }
    }

    const bool is_varlen  = params.cu_seqlens_q != nullptr && params.cu_seqlens_k != nullptr;
    const bool is_even_MN = params.seqlen_k % Kernel_traits::kBlockN == 0
        && params.seqlen_q % Kernel_traits::kBlockM == 0
        && (!is_varlen || params.b == 1);
    const bool has_alibi = (params.alibi_slopes_ptr not_eq nullptr);
    // causal 且 seqlen_k - seqlen_q 可能不是 kBlockN 整数倍时多 mask 一个 N tile.
    // varlen 下 cu_seqlens_q/cu_seqlens_k 可能是内容相同但对象不同的 tensor,
    // 不能靠指针判断自注意力; 统一保守走 extra mask, 由 Rest loop 的运行时
    // n_block_loop + 1 < n_block_max 保护避免越界预取.
    const bool needs_extra_mask = Is_causal && !is_even_MN;

    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        BOOL_SWITCH(is_varlen, Is_Varlen, [&] {
            BOOL_SWITCH(is_gqa, Is_GQA, [&] {
                constexpr int IsEvenKConst = true;
                BOOL_SWITCH(is_swa, Is_local, [&] {
                    BOOL_SWITCH(has_alibi, Has_Alibi, [&]{
                        constexpr bool ReturnSoftmaxConst = false; // gfx92a FP8 不返回 P
                        constexpr bool StoreLSEConst = true;       // LSE 始终保存
                        LAYOUT_SWITCH(params.layout, [&]{
                            BOOL_SWITCH(needs_extra_mask, NeedsExtraMaskConst, [&] {
                                auto kernel = &flash_fp8_fwd_kernel_gfx92a<Kernel_traits, Is_dropout, Is_causal, Is_local&&!Is_causal, IsEvenMNConst && IsEvenKConst && !Is_local && !ReturnSoftmaxConst && Kernel_traits::kHeadDim <= 256, true/*Is_even_K*/, Is_Varlen, Is_causal && NeedsExtraMaskConst, StoreLSEConst, Has_Alibi, Is_GQA, Layout>;
                                kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            });
                        });
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_gfx92a(Flash_fwd_params &params, hipStream_t stream) {
    auto& instance    = DeviceProperties<Kernel_traits, FAFUNC::FORWARD, true/*MLS_Enabled*/>::GetInstance();
    params.cu_count   = instance.cu_count;
    size_t smem_size  = instance.lds_size;
    const char* fa_debug = std::getenv("FA_DEBUG");
    const bool do_fa_debug = fa_debug != nullptr;
    if (do_fa_debug) {
        printf("[gfx92a launch] gcn_arch=%d cu_count=%d smem_size=%zu q_smem=%zu k_smem=%zu v_smem=%zu seqlen_q=%d seqlen_k=%d h=%d b=%d causal=%d layout=%d\n",
               instance.gcn_arch, params.cu_count, smem_size,
               Kernel_traits::q_smem_size, Kernel_traits::k_smem_size, Kernel_traits::v_smem_size,
               params.seqlen_q, params.seqlen_k, params.h, params.b,
               static_cast<int>(Is_causal), params.layout);
    }
    const bool is_swa = ((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal);

    int num_m_block   = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    const int n_heads_grid = params.h * Kernel_traits::SplitD;
    dim3 grid(num_m_block, n_heads_grid, params.b);

    CausalPairPlan plan{false, 0, 0, 0, 0};
    if constexpr (Is_causal) {
        // 1) 只认 128x128 这套 tile
        constexpr bool kPairHeaddim =
            (Kernel_traits::kHeadDim == 128 && Kernel_traits::kHeadDimV == 128 &&
             Kernel_traits::kBlockM  == 128 && Kernel_traits::kBlockN  == 128);

        if constexpr (kPairHeaddim) {
            const int m_eff = (params.seqlen_q + Kernel_traits::kBlockM / 2) / Kernel_traits::kBlockM;  // 四舍五入

            // 2) 只放开: 等长 + BSHD(layout 1) + 连续 KV(非 paged)
            const bool is_varlen_gate = (params.cu_seqlens_q != nullptr && params.cu_seqlens_k != nullptr);
            const bool load_uniform = !is_varlen_gate
                    || ((long long)params.total_q == (long long)params.b * params.seqlen_q &&
                        (long long)params.total_k == (long long)params.b * params.seqlen_k);
            const bool pair_path_ok = load_uniform &&
                    (params.layout == 1) && (params.block_table == nullptr);

            if (pair_path_ok) {
                plan = causal_pair_grid_enabled(
                    kCausalPairCfg_gfx92a_128x128, params.h, n_heads_grid, params.h_k, params.b,
                    num_m_block, m_eff, params.cu_count, kGfx92aFwdCtasPerCu);
            }

            if (plan.use_pair) {
                grid = dim3((unsigned)(plan.n_pair + plan.dissolve_pairs), 1, 1);   // 1D 配对网格
            } else {
                grid = dim3(n_heads_grid, params.b, num_m_block);                   // 3D LPT 网格
            }
        } else {
            grid = dim3(n_heads_grid, params.b, num_m_block);                       // 其它 tile: LPT
        }
    }

    const bool is_varlen  = params.cu_seqlens_q != nullptr && params.cu_seqlens_k != nullptr;
    const bool is_even_MN = !is_varlen && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool has_alibi = (params.alibi_slopes_ptr not_eq nullptr);

    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        constexpr int IsEvenKConst = true;
        BOOL_SWITCH(is_varlen, Is_Varlen, [&] {
            BOOL_SWITCH(is_swa, Is_local, [&] {
                BOOL_SWITCH(has_alibi, Has_Alibi, [&]{
                    constexpr bool ReturnSoftmaxConst = false;
                    BOOL_SWITCH(!plan.use_pair, Is_Lpt, [&]{
                        LAYOUT_SWITCH(params.layout, [&]{
                            auto kernel = &flash_fwd_kernel_gfx92a<Kernel_traits, Is_Lpt, Is_dropout, Is_causal, Is_local&&!Is_causal, IsEvenMNConst && IsEvenKConst && !Is_local && !ReturnSoftmaxConst && Kernel_traits::kHeadDim <= 256, true/*Is_even_K*/, Is_Varlen, ReturnSoftmaxConst && Is_dropout, Has_Alibi, Layout>;
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                        });
                    });
                });
            });
        });
    });
}



template<typename T>
void run_mha_fwd_hdim16(Flash_fwd_params &params, hipStream_t stream) {
    // Tile sizes tuned on gfx936 (BW). Varlen keeps 128x64: smaller tiles only win
    // when every sequence is short and lose up to 2x once a long sequence is present.
    int seq_len = params.seqlen_q;
    const bool is_varlen = params.cu_seqlens_q != nullptr || params.cu_seqlens_k != nullptr;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if (!is_varlen && seq_len >= 512)
                run_flash_fwd_hdim16<Flash_fwd_hdim16_kernel_traits<128, 128, 2, 32, T>, true, Is_causal>(params, stream);
            else
                run_flash_fwd_hdim16<Flash_fwd_hdim16_kernel_traits<64, 64, 2, 32, T>, true, Is_causal>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if (seq_len < 64)
                run_flash_fwd_hdim16<Flash_fwd_hdim16_kernel_traits<32, 64, 2, 32, T>, Is_dropout, Is_causal>(params, stream);
            else if (seq_len < 128)
                run_flash_fwd_hdim16<Flash_fwd_hdim16_kernel_traits<64, 64, 2, 32, T>, Is_dropout, Is_causal>(params, stream);
            else if (is_varlen)
                run_flash_fwd_hdim16<Flash_fwd_hdim16_kernel_traits<128, 64, 2, 32, T>, Is_dropout, Is_causal>(params, stream);
            else if (Is_causal ? seq_len < 1024 : seq_len < 512)
                run_flash_fwd_hdim16<Flash_fwd_hdim16_kernel_traits<Is_causal ? 64 : 128, 64, 2, 32, T>, Is_dropout, Is_causal>(params, stream);
            else
                run_flash_fwd_hdim16<Flash_fwd_hdim16_kernel_traits<128, 128, 2, 32, T>, Is_dropout, Is_causal>(params, stream);
        });
    }
}

template<typename T>
void run_mha_fwd_hdim32(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int Headdim = 32;
    int seq_len = params.seqlen_q;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 32, 32, 32, 32, 2, false, false, T>, true, Is_causal>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if (seq_len >= 1024 && getArch() == 936) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                return;
            }
            if(seq_len < 64)
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim,  32, 32, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            else if(seq_len < 128)
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 32, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            else if(seq_len < 256)
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 32, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            else
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 32, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
        });
    }
#endif
}

// Common parameter preparation; tile selection belongs to each head-dim launcher.
template<int PhysicalHeadDim, int ComputeDim>
bool prepare_mha_fwd_native(Flash_fwd_params& params) {
    static_assert(PhysicalHeadDim >= 32 && PhysicalHeadDim % 8 == 0);
    static_assert(ComputeDim % 32 == 0 && PhysicalHeadDim <= ComputeDim &&
                  PhysicalHeadDim > ComputeDim - 32);
    const int arch = getArch();
    if (params.d != PhysicalHeadDim || params.d_value != PhysicalHeadDim ||
        (arch != 936 && arch != 938) || params.is_e4m3 || params.is_e5m2 ||
        (params.layout != 0 && params.layout != 1) || params.seqused_k != nullptr ||
        params.attn_mask != nullptr || params.padding_mask != nullptr ||
        params.block_table != nullptr || params.leftpad_k != nullptr ||
        params.softcap != 0.f || !(params.p_dropout > 0.f && params.p_dropout <= 1.f)) {
        std::fprintf(stderr, "[flash-attn] native headdim=%d requires gfx936/gfx938, "
                     "matching fp16/bf16 Q/K/V, BHSD/BSHD, regular dense/varlen "
                     "attention, no softcap, and p_dropout expressed as keep probability\n",
                     PhysicalHeadDim);
        std::abort();
    }
    if (params.b == 0 || params.seqlen_q == 0) return false;
    params.d_rounded = ComputeDim;
    params.d_value_rounded = ComputeDim;
    params.num_splits = 1;
    if (params.cu_seqlens_q != nullptr || params.cu_seqlens_k != nullptr) {
        params.is_seqlens_k_cumulative = true;
    }
    if (params.is_causal) params.window_size_right = 0;
    return true;
}

template<typename T>
void run_mha_fwd_hdim40(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int PhysicalHeadDim = 40;
    constexpr int Headdim = 64;
    if (!prepare_mha_fwd_native<PhysicalHeadDim, Headdim>(params)) return;
    int seq_len = params.seqlen_q;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 128, 32, 32, 32, 2, false, false, T>, true, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            // gfx936 causal D64 uses WaveM16 for small grids, bounded by the measured CTA range.
            if constexpr (Is_causal) {
                if (seq_len > 64 && seq_len <= 2048 &&
                    params.h == params.h_k && params.layout == 1 &&
                    getArch() == 936) {
                    const auto& device = DeviceProperties<
                        Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>,
                        FAFUNC::FORWARD>::GetInstance();
                    const long long row_ctas =
                        static_cast<long long>(params.b) * params.h * ((seq_len + 127) / 128);
                    if (row_ctas <= 2LL * device.cu_count) {
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 128, 32, 16, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
                        return;
                    }
                }
            }
            if (seq_len <= 64 && params.seqlen_k <= 64 && getArch() == 936) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 16, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
                return;
            }
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
        });
    }
#endif
}

template<typename T>
void run_mha_fwd_hdim64(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int Headdim = 64;
    int seq_len = params.seqlen_q;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 128, 32, 32, 32, 2, false, false, T>, true, Is_causal>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            // gfx936 causal D64 uses WaveM16 for small grids, bounded by the measured CTA range.
            if constexpr (Is_causal) {
                if (seq_len > 64 && seq_len <= 2048 &&
                    params.h == params.h_k && params.layout == 1 &&
                    getArch() == 936) {
                    const auto& device = DeviceProperties<
                        Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>,
                        FAFUNC::FORWARD>::GetInstance();
                    const long long row_ctas =
                        static_cast<long long>(params.b) * params.h * ((seq_len + 127) / 128);
                    if (row_ctas <= 2LL * device.cu_count) {
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 128, 32, 16, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                        return;
                    }
                }
            }
            if (seq_len <= 64 && params.seqlen_k <= 64 && getArch() == 936) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 16, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                return;
            }
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
        });
    }
#endif
}

template<typename T>
void run_mha_fwd_hdim72(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int PhysicalHeadDim = 72;
    constexpr int Headdim = 96;
    if (!prepare_mha_fwd_native<PhysicalHeadDim, Headdim>(params)) return;
    bool is_sm8x = 1;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, true, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if constexpr(!Is_causal) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
            } else if (params.seqlen_q >= 512 && params.seqlen_k >= 512) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
            } else {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
            }
        });
    }
#endif
}

template<typename T>
void run_mha_fwd_hdim80(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int PhysicalHeadDim = 80;
    constexpr int Headdim = 96;
    if (!prepare_mha_fwd_native<PhysicalHeadDim, Headdim>(params)) return;
    bool is_sm8x = 1;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, true, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if constexpr(!Is_causal) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
            } else if (params.seqlen_q >= 512 && params.seqlen_k >= 512) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
            } else {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal, PhysicalHeadDim, PhysicalHeadDim>(params, stream);
            }
        });
    }
#endif
}

template<typename T>
void run_mha_fwd_hdim96(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int Headdim = 96;
    bool is_sm8x = 1;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, true, Is_causal>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if constexpr(!Is_causal) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            } else {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            }
        });
    }
#endif
}

template<typename T>
void run_mha_fwd_hdim128(Flash_fwd_params &params, hipStream_t stream) {
    constexpr int Headdim = 128;
    int seq_len = params.seqlen_q;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, true, Is_causal>(params, stream);
        });
    } else {
        constexpr bool Is_dropout = false;
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            // if arch >= 938, new MLS is allowed
            int gcn_arch = getArch();
            if (gcn_arch == 930 and std::getenv("FA_FWD_NO_MLS") == nullptr) {
                run_flash_fwd_gfx92a<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            } else if (gcn_arch >= 938 and std::getenv("FA_FWD_NO_MLS") == nullptr) {
                if (params.qkvheaddim_compute == 96) {
                    if (params.qkvheaddim_tail_tile16 == 1)
                        run_flash_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T, T, T, 64, 96, 96, 1>, Is_dropout, Is_causal>(params, stream);
                    else
                        run_flash_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T, T, T, 64, 96, 96, 2>, Is_dropout, Is_causal>(params, stream);
                }
                else
                    run_flash_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            } else {
                if (gcn_arch == 936) {
                    // WaveM32/M128 starts at S2048 non-causal or S4096 causal.
                    // Non-causal S>=16384 uses N64; other long sequences use N128.
                    if (!Is_causal && seq_len >= 2048) {
                        if (seq_len >= 16384) {
                            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                        } else {
                            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                        }
                        return;
                    }
                    if (Is_causal && seq_len >= 4096) {
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                        return;
                    }
                    // Short/medium: 64xN WaveM16.
                    if (seq_len >= 32 &&
                        ((!Is_causal && seq_len < 96) ||
                         (Is_causal && seq_len <= 96) ||
                         (seq_len >= 160 && seq_len < 224))) {
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 16, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                        return;
                    }
                    if (seq_len >= 96) {
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 128, 32, 16, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                        return;
                    }
                    // All lengths >= 32 have selected a tile above.
                    run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 32, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                } else {
                    // Fallback kernels keep BLOCK_N >= 64 for double prefetch.
                    if (seq_len < 32)
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 32, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                    else if (seq_len < 64)
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                    else if (seq_len < 128)
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                    else
                        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                }
            }
        });
    }
}

template<typename T>
void run_fp8_mha_fwd_hdim128(Flash_fwd_params &params, hipStream_t stream) {
    constexpr int Headdim = 128;
    constexpr bool Is_dropout = false;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        int gcn_arch = getArch();
        if (gcn_arch == 930) {
            run_flash_fp8_fwd_gfx92a<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_dropout, Is_causal>(params, stream);
        } else if (gcn_arch >= 938) {
            run_flash_fp8_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_dropout, Is_causal>(params, stream);
        } else {
            printf("\x1b[31mfp8 is not supported in this arch!\033[0m\n");
        }
    });
}

#ifndef HEADDIM_128_ONLY
template<typename T>
void run_fp8_mha_fwd_hdim192(Flash_fwd_params &params, hipStream_t stream) {
    constexpr int Headdim = 192;
    constexpr bool Is_dropout = false;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        if (getArch() >= 938) {
            if constexpr (Is_causal) {
                // The smaller N tile keeps the D192 FP32 row sum out of excessive spills.
                run_flash_fp8_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_dropout, Is_causal>(params, stream);
            } else {
                run_flash_fp8_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_dropout, Is_causal>(params, stream);
            }
        } else {
            printf("fp8 D192 forward is not supported in this arch!\n");
        }
    });
}

template<typename T>
void run_fp8_mha_fwd_qkhdim192_vhdim128(Flash_fwd_params &params, hipStream_t stream) {
    constexpr int HeaddimQK = 192;
    constexpr int HeaddimV  = 128;
    constexpr bool Is_dropout = false;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        if (getArch() >= 938) {
            run_flash_fp8_fwd_gfx938<Flash_fwd_kernel_traits<HeaddimQK, HeaddimV, 128, 128, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_dropout, Is_causal>(params, stream);
        } else {
            printf("fp8 QK192/V128 forward is not supported in this arch!\n");
        }
    });
}

template<typename T>
void run_fp8_mha_fwd_hdim256(Flash_fwd_params &params, hipStream_t stream) {
    constexpr int Headdim = 256;
    constexpr bool Is_dropout = false;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        int gcn_arch = getArch();
        if (gcn_arch >= 938) {
            run_flash_fp8_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_dropout, Is_causal>(params, stream);
        } else if (gcn_arch == 930) {
            run_flash_fp8_fwd_gfx92a<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_dropout, Is_causal>(params, stream);
        } else {
            printf("\x1b[31mfp8 is not supported in this arch!\033[0m\n");
        }
    });
}
#endif


template<typename T>
void run_mha_fwd_hdim160(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int Headdim = 160;
    bool is_sm8x = 1;
    if (params.p_dropout < 1.f) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, true, Is_causal>(params, stream);
        });
    } else {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, Is_causal ? 64: 128, 64, 32, 32, 32, 2, false, false, T>, false, Is_causal>(params, stream);
        });
    }
#endif
}

template<typename T>
void run_mha_fwd_hdim192(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int Headdim = 192;
    BOOL_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            int gcn_arch = getArch();
            if (gcn_arch == 930 and not Is_dropout and std::getenv("FA_FWD_NO_MLS") == nullptr) {
                run_flash_fwd_gfx92a<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            } else if (gcn_arch >= 938 and std::getenv("FA_FWD_NO_MLS") == nullptr) {
                run_flash_fwd_gfx938<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            } else {
                if (params.seqlen_q < 128)
                    run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
                else
                    run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream);
            }
        });
    });
#endif
}

template<typename T>
void run_mha_fwd_qkhdim192_vhdim128(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int HeaddimQK = 192;
    constexpr int HeaddimV  = 128;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        int gcn_arch = getArch();
        if (gcn_arch == 930 and std::getenv("FA_FWD_NO_MLS") == nullptr) {
            run_flash_fwd_gfx92a<Flash_fwd_kernel_traits<HeaddimQK, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T>, false/*dropout*/, Is_causal>(params, stream);
        } else if (gcn_arch >= 938 and std::getenv("FA_FWD_NO_MLS") == nullptr) {
            run_flash_fwd_gfx938<Flash_fwd_kernel_traits<HeaddimQK, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T>, false/*dropout*/, Is_causal>(params, stream);
        } else {
            if (params.seqlen_q < 128)
                run_flash_fwd<Flash_fwd_kernel_traits<HeaddimQK, HeaddimV, 64, 32, 32, 32, 32, 2, false, false, T>, false/*dropout*/, Is_causal>(params, stream);
            else
                run_flash_fwd<Flash_fwd_kernel_traits<HeaddimQK, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T>, false/*dropout*/, Is_causal>(params, stream);
        }
    });
#endif
}

template<typename T>
void run_mha_fwd_hdim224(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int Headdim = 224;
    int device;
    HIP_CHECK(hipGetDevice(&device));
    int max_smem_per_block;
    hipError_t status_ = hipDeviceGetAttribute(
        &max_smem_per_block, hipDeviceAttributeSharedMemPerBlockOptin, device);
    BOOL_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 32, 32, 32, 32, 1, false, false, T>, Is_dropout, Is_causal>(params, stream);
        });
    });
#endif
}

template<typename T>
void run_mha_fwd_hdim256(Flash_fwd_params &params, hipStream_t stream) {
#ifndef HEADDIM_128_ONLY
    constexpr int Headdim = 256;
    BOOL_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            // run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_dropout, Is_causal>(params, stream); // exp intrinsic lead to unstable results
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, Headdim, 32, 32, 32, 32, 32, 1, false, false, T>, Is_dropout, Is_causal>(params, stream);
        });
    });
#endif
}


template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd_padding_mask_launcher(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance   = DeviceProperties<Kernel_traits, FAFUNC::FORWARD>::GetInstance();
    size_t smem_size = instance.lds_size_legacy;
    int num_m_block  = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h, params.b);

    constexpr bool IsEvenMNConst = false;
    BOOL_SWITCH(params.h != params.h_k, Is_GQA, [&] {
        BOOL_SWITCH(params.layout, USE_BSHD_LAYOUT, [&] {
            auto kernel = &flash_fwd_padding_mask_kernel<Kernel_traits, false/*dropout*/, Is_causal, false/*Is_local*/, IsEvenMNConst, true, false/*return softmax*/, false/*Has_Alibi*/, Is_GQA, USE_BSHD_LAYOUT>;
            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
        });
    });
}


template<typename T, int Headdim>
void run_flash_fwd_padding_mask(Flash_fwd_params &params, hipStream_t stream) {
    int seq_len = params.seqlen_q;
    // causal / 非 causal 两套在此展开（写法与 run_mha_fwd_hdimXX 一致）。
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        if (seq_len < 32)
            run_flash_fwd_padding_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 32, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        else if (seq_len < 64)
            run_flash_fwd_padding_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        else if(seq_len < 128)
            run_flash_fwd_padding_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        else
            run_flash_fwd_padding_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
    });
}


template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd_attn_mask_launcher(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance   = DeviceProperties<Kernel_traits, FAFUNC::FORWARD>::GetInstance();
    // Shared Q/K/V LDS uses the compact footprint.
    size_t smem_size = instance.lds_size;
    int num_m_block  = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h, params.b);

    constexpr bool IsEvenMNConst = false; // not sure
    BOOL_SWITCH(params.h != params.h_k, Is_GQA, [&] {
        BOOL_SWITCH(params.layout, USE_BSHD_LAYOUT, [&] {
            auto kernel = &flash_fwd_attn_mask_kernel<Kernel_traits, false/*dropout*/, Is_causal, false/*Is_local*/, IsEvenMNConst, true, false/*return softmax*/, false/*Has_Alibi*/, Is_GQA, USE_BSHD_LAYOUT>;
            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
        });
    });
}


template<typename T, int Headdim>
void run_flash_fwd_attn_mask(Flash_fwd_params &params, hipStream_t stream) {
    int seq_len = params.seqlen_q;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        if (seq_len < 32)
            run_flash_fwd_attn_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 32, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        else if (seq_len < 64)
            run_flash_fwd_attn_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 64, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        else if(seq_len < 128)
            run_flash_fwd_attn_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        else
            run_flash_fwd_attn_mask_launcher<Flash_fwd_kernel_traits<Headdim, Headdim, 128, 128, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
    });
}


template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd_prefix_prefill_launcher(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance   = DeviceProperties<Kernel_traits, FAFUNC::FORWARD>::GetInstance();
    size_t smem_size = instance.lds_size_legacy;
    int num_m_block  = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    constexpr bool IsEvenMNConst = false;
    LAYOUT_SWITCH(params.layout, [&] {
        // 同 run_mha_fwd* 的 is_swa 口径: wl == 0 也是真窗口 (只留 delta == 0), 旧判据 wl > 0 会算成全量。
        BOOL_SWITCH((params.window_size_left >= 0 or params.window_size_right >= 0) and !Is_causal, Is_local, [&] {
            dim3 grid = Layout == 0
                ? dim3(num_m_block * params.h_h_k_ratio, params.h_k, params.b)
                : dim3(params.h, params.b, num_m_block);
            auto kernel = &flash_fwd_prefix_prefill_kernel<Kernel_traits, false/*dropout*/, Is_causal, Is_local, IsEvenMNConst, false/*return softmax*/, false/*Has_Alibi*/, false/*Is_GQA*/, Layout, Flash_fwd_params>;
            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
        });
    });
}

template<typename Kernel_traits, bool Is_causal>
void run_flash_mixed_fwd_prefix_prefill_launcher(Flash_fwd_params &params, hipStream_t stream) {
    auto& instance = DeviceProperties<Kernel_traits, FAFUNC::FORWARD>::GetInstance();
    const size_t smem_size = instance.lds_size;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    constexpr bool IsEvenMNConst = false;
    LAYOUT_SWITCH(params.layout, [&] {
        // 同 run_flash_fwd_prefix_prefill_launcher。
        BOOL_SWITCH((params.window_size_left >= 0 or params.window_size_right >= 0) and !Is_causal, Is_local, [&] {
            const dim3 grid = Layout == 0 ? dim3(num_m_block * params.h_h_k_ratio, params.h_k, params.b)
                                         : dim3(params.h, params.b, num_m_block);
            auto kernel = &flash::flash_mixed_fwd_prefix_prefill_kernel<
                Kernel_traits, false /*dropout*/, Is_causal, Is_local, IsEvenMNConst, false /*return softmax*/,
                false /*Has_Alibi*/, false /*Is_GQA*/, Layout, Flash_fwd_params>;
            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
        });
    });
}


template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd_prefix_prefill_gfx938_launcher(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance   = DeviceProperties<Kernel_traits, FAFUNC::FORWARD, true/*MLS_enabled*/>::GetInstance();
    size_t smem_size = instance.lds_size;
    int num_m_block  = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(params.h, params.b, num_m_block);

    constexpr bool IsEvenMNConst = false;
    const bool is_local = !Is_causal && (params.window_size_left >= 0 || params.window_size_right >= 0);
    BOOL_SWITCH(is_local, Is_local, [&] {
        auto kernel = &flash_fwd_prefix_prefill_gfx938_kernel<Kernel_traits, false, false/*dropout*/, Is_causal, Is_local, IsEvenMNConst, true, false/*return softmax*/, false/*Has_Alibi*/, 1/*layout*/, Flash_fwd_params>;
        kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
    });
}


template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd_prefix_prefill_gfx92a_launcher(Flash_fwd_params &params, hipStream_t stream) {

    auto& instance   = DeviceProperties<Kernel_traits, FAFUNC::FORWARD, true/*MLS_enabled*/>::GetInstance();
    size_t smem_size = instance.lds_size;
    int num_m_block  = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(params.h, params.b, num_m_block);

    constexpr bool IsEvenMNConst = false;
    // 同普通 forward 的 is_swa 口径 (wl == 0 也算真窗口; 旧判据 wl > 0 会把 (0,*) 算成全量)。
    // gfx938 分支 (:745) 仍是 wl > 0: 它的 rest loop 没收窄, 放开 (0,*) 会越界读 block_table。
    const bool is_local = !Is_causal && (params.window_size_left >= 0 || params.window_size_right >= 0);
    BOOL_SWITCH(is_local, Is_local, [&] {
        auto kernel = &flash_fwd_prefix_prefill_gfx92a_kernel<Kernel_traits, false, false/*dropout*/, Is_causal, Is_local, IsEvenMNConst, true, false/*return softmax*/, false/*HasAlibi*/, 1/*layout*/, Flash_fwd_params>;
        kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
    });
}


template<typename T, int Headdim, int HeaddimV>
void run_flash_fwd_prefix_prefill(Flash_fwd_params &params, hipStream_t stream) {
    // is_causal = false, used in cascade attention
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        const bool use_mls_prefix = std::getenv("FA_FWD_NO_MLS") == nullptr && ((Headdim == 128 and HeaddimV == 128) or (Headdim == 192 and HeaddimV == 128));
        const bool use_mls_prefix_92a = std::getenv("FA_FWD_NO_MLS") == nullptr && ((Headdim == 128 and HeaddimV == 128)
                                                                               or (Headdim == 192 and HeaddimV == 128)
                                                                               or (Headdim == 192 and HeaddimV == 192));
        const int gcn_arch = getArch();
        if (gcn_arch == 930 and use_mls_prefix_92a) {
            if constexpr (Headdim == 192)
                run_flash_fwd_prefix_prefill_gfx92a_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
            else
                run_flash_fwd_prefix_prefill_gfx92a_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 128, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        } else if (gcn_arch >= 938 and use_mls_prefix) {
            if constexpr (Headdim == 192)
                run_flash_fwd_prefix_prefill_gfx938_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
            else if (params.page_block_size == 64)
                run_flash_fwd_prefix_prefill_gfx938_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
            else
                run_flash_fwd_prefix_prefill_gfx938_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 128, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        } else {
            int seq_len = params.seqlen_q;
            if (seq_len < 32)
                run_flash_fwd_prefix_prefill_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 32, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
            else if (seq_len < 64 or Headdim >= 256)
                run_flash_fwd_prefix_prefill_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 64, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
            else if (seq_len < 128 or params.page_block_size == 64)
                run_flash_fwd_prefix_prefill_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
            else
                run_flash_fwd_prefix_prefill_launcher<Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 128, 32, 32, 32, 2, false, false, T>, Is_causal>(params, stream);
        }
    });
}


template<typename Kernel_traits, bool Is_causal>
void run_flash_fp8_fwd_prefix_prefill_launcher_gfx938(Flash_fwd_params &params, hipStream_t stream) {
    constexpr bool NeedsWideFp8MlsLds = Kernel_traits::kHeadDim > 128 || Kernel_traits::kHeadDimV > 128;
    size_t smem_size = NeedsWideFp8MlsLds ? 32 * 1024 : 16 * 1024;
    int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;

    dim3 grid = Is_causal ? dim3(params.h, params.b, num_m_block)
                          : dim3(num_m_block, params.h, params.b);

    constexpr bool Has_Alibi = false;
    const bool is_local = !Is_causal && params.window_size_left > 0 && params.window_size_right >= 0;
    BOOL_SWITCH(params.softmax_lse_ptr != nullptr, ReturnSoftmaxConst, [&] {
        BOOL_SWITCH(is_local, IsLocalConst, [&] {
            LAYOUT_SWITCH(params.layout, [&]{
                auto launch = [&](auto assume_no_empty_causal_rows) {
                    constexpr bool AssumeNoEmptyCausalRows = decltype(assume_no_empty_causal_rows)::value;
                    auto kernel = &flash_fp8_fwd_prefix_prefill_kernel_gfx938<Kernel_traits, true/*Is_training*/, false/*Is_dropout*/, Is_causal, IsLocalConst, true/*Is_even_K*/, ReturnSoftmaxConst, Has_Alibi, Layout, AssumeNoEmptyCausalRows>;
                    kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                };
                if constexpr (Is_causal && Kernel_traits::kHeadDim == 192) {
                    // For a single sequence with K at least as long as Q, every
                    // causal query row has a visible key.  Keep the fast softmax
                    // specialization while retaining the guarded variant for
                    // unequal or batched varlen requests.
                    if (params.b == 1 && params.seqlen_q <= params.seqlen_k) {
                        launch(std::true_type{});
                    } else {
                        launch(std::false_type{});
                    }
                } else {
                    launch(std::false_type{});
                }
            });
        });
    });
}

template<typename Kernel_traits>
void run_flash_fp8_fwd_prefix_prefill_launcher_gfx92a(Flash_fwd_params &params, hipStream_t stream) {

    constexpr size_t smem_size = 32 * 1024;
    int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;

    constexpr bool Is_local = false;
    constexpr bool StoreLSEConst = true;
    constexpr bool Has_Alibi = false;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        dim3 grid = Is_causal ? dim3(params.h, params.b, num_m_block)
                              : dim3(num_m_block, params.h, params.b);
        LAYOUT_SWITCH(params.layout, [&]{
            auto kernel = &flash_fp8_fwd_prefix_prefill_kernel_gfx92a<Kernel_traits, true/*Is_training*/, false/*Is_dropout*/, Is_causal, Is_local, true/*Is_even_K*/, StoreLSEConst, Has_Alibi, Layout>;
            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
        });
    });
}

template<typename T, int Headdim, int HeaddimV>
void run_fp8_flash_fwd_prefix_prefill(Flash_fwd_params &params, hipStream_t stream) {
    int gcn_arch = getArch();
    if constexpr (Headdim == 128 && HeaddimV == 128) {
        if (gcn_arch == 930) {
            run_flash_fp8_fwd_prefix_prefill_launcher_gfx92a<
                Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 128, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>>(params, stream);
            return;
        }
    }
    if (gcn_arch == 936 && params.is_e5m2) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            const int seq_len = params.seqlen_q;
            if (seq_len < 32) {
                run_flash_mixed_fwd_prefix_prefill_launcher<
                    Flash_fp8_bf16_fwd_kernel_traits<Headdim, HeaddimV, 32, 64, 32, 32, 32, 2, T>, Is_causal>(
                    params, stream);
            } else if (seq_len < 64 or Headdim >= 256) {
                run_flash_mixed_fwd_prefix_prefill_launcher<
                    Flash_fp8_bf16_fwd_kernel_traits<Headdim, HeaddimV, 64, 64, 32, 32, 32, 2, T>, Is_causal>(
                    params, stream);
            } else if (seq_len < 128 or params.page_block_size == 64) {
                run_flash_mixed_fwd_prefix_prefill_launcher<
                    Flash_fp8_bf16_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, T>, Is_causal>(
                    params, stream);
            } else {
                run_flash_mixed_fwd_prefix_prefill_launcher<
                    Flash_fp8_bf16_fwd_kernel_traits<Headdim, HeaddimV, 128, 128, 32, 32, 32, 2, T>, Is_causal>(
                    params, stream);
            }
        });
        return;
    }
    if (gcn_arch >= 938) {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if constexpr (Headdim == 192) {
                // D192 Q/K uses its dedicated K layout independently of V width.
                // B64 loaders require four waves even for short query sequences.
                if (params.page_block_size == 64 || (Is_causal && HeaddimV == 192)) {
                    run_flash_fp8_fwd_prefix_prefill_launcher_gfx938<
                        Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_causal>(params, stream);
                } else {
                    run_flash_fp8_fwd_prefix_prefill_launcher_gfx938<
                        Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 128, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_causal>(params, stream);
                }
            } else if (params.page_block_size == 64) {
                if (params.seqlen_q <= 128) {
                    run_flash_fp8_fwd_prefix_prefill_launcher_gfx938<
                        Flash_fwd_kernel_traits<Headdim, HeaddimV, 64, 64, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_causal>(params, stream);
                } else {
                    run_flash_fp8_fwd_prefix_prefill_launcher_gfx938<
                        Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_causal>(params, stream);
                }
            } else {
                if constexpr (Headdim == 256 && HeaddimV == 256) {
                    // Keep the D256 kernel on B64 and consume each 128-token page in two tiles.
                    run_flash_fp8_fwd_prefix_prefill_launcher_gfx938<
                        Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 64, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_causal>(params, stream);
                } else {
                    run_flash_fp8_fwd_prefix_prefill_launcher_gfx938<
                        Flash_fwd_kernel_traits<Headdim, HeaddimV, 128, 128, 32, 32, 32, 2, false, false, T, Float16, fp8_e4m3>, Is_causal>(params, stream);
                }
            }
        });
    } else {
        printf("\x1b[31mfp8 prefix_prefill is not supported in this arch!\033[0m\n");
    }
}

// Apply mask/additive/bias between QK and softmax.
template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN,
         bool Return_softmax, bool Has_alibi, int Layout, bool Use_mask, bool Use_additive_mask, bool Use_attn_bias,
         typename PrefetchConfig = AttnMaskDefaultConfig<Kernel_traits::kWaveM>>
__global__ void __launch_bounds__(256, 1) flash_fwd_attnmask_kernel(Flash_fwd_params_attnmask params) {
    static_assert(!(Is_causal && Is_local));
    const int warp_id = __builtin_amdgcn_readfirstlane(int(threadIdx.x) / 64);
    flash::compute_attn_mha_attnmask_1rowblock<Kernel_traits, /*Is_training=*/true,
        Is_dropout, Is_causal, Is_local, Is_even_MN, Return_softmax, Has_alibi, Layout,
        Use_mask, Use_additive_mask, Use_attn_bias, Flash_fwd_params_attnmask, PrefetchConfig>(
            params, blockIdx.z, blockIdx.y, blockIdx.x, warp_id);
}

template<typename KernelTraits, bool UseAdditive, typename PrefetchConfig>
__global__ void __launch_bounds__(256, 1)
flash_fwd_attnmask_prefetched_kernel(Flash_fwd_params_attnmask params) {
#if defined(__gfx936__) || defined(__gfx938__)
    const int warp_id = __builtin_amdgcn_readfirstlane(int(threadIdx.x) / 64);
    flash::compute_attn_mha_attnmask_1rowblock_gfx936<KernelTraits,
        true, false, false, false, false, false, false, 1, false, UseAdditive, true,
        Flash_fwd_params_attnmask, PrefetchConfig>(
            params, blockIdx.z, blockIdx.y, blockIdx.x, warp_id);
#endif
}

template<typename Element, bool UseAdditive, typename PrefetchConfig>
void run_mha_fwd_attnmask_prefetched_(Flash_fwd_params_attnmask& params, hipStream_t stream) {
    using KernelTraits = Flash_fwd_kernel_traits<32, 32, 64, 64, 32, 16, 32, 2, false, false, Element>;
    auto& device = DeviceProperties<KernelTraits, FAFUNC::FORWARD>::GetInstance();
    params.cu_count = device.cu_count;
    const dim3 grid((params.seqlen_q + KernelTraits::kBlockM - 1) / KernelTraits::kBlockM,
                    params.h, params.b);
    flash_fwd_attnmask_prefetched_kernel<KernelTraits, UseAdditive, PrefetchConfig>
        <<<grid, KernelTraits::kNThreads, device.lds_size, stream>>>(params);
}

template<typename Element, bool AddressVectorize>
void run_mha_fwd_attnmask_s49_(Flash_fwd_params_attnmask& params, hipStream_t stream) {
    run_mha_fwd_attnmask_prefetched_<Element, true, AttnMaskRawPrefetchConfig<AddressVectorize, 49, 49>>(
        params, stream);
}

template<typename Element, bool UseAdditive, bool AddressVectorize>
void run_mha_fwd_attnmask_strided_(Flash_fwd_params_attnmask& params, hipStream_t stream) {
    const uint64_t row_ctas = static_cast<uint64_t>(params.b) * params.h *
        ((params.seqlen_q + 63) / 64);
    // Small grids retain Raw except for single-column K tails.
    if (attnmask_arch_id() == 936 && params.seqlen_k >= 128 &&
        (params.attn_bias_seq_q_stride & 1) != 0 &&
        (!UseAdditive || (params.additive_mask_seq_q_stride & 1) != 0) &&
        (row_ctas > 64 || params.seqlen_k % 64 == 1)) {
        using Config = AttnMaskPackedPrefetchConfig<AttnMaskPackedLoad::AlignedWindow>;
        run_mha_fwd_attnmask_prefetched_<Element, UseAdditive, Config>(params, stream);
        return;
    }
    run_mha_fwd_attnmask_prefetched_<Element, UseAdditive, AttnMaskRawPrefetchConfig<AddressVectorize>>(
        params, stream);
}

// gfx936/gfx938 use shared register staging; other architectures use the portable body.
// Short gfx936 sequences use 64x64 tiles for parallelism.
template<typename T, int Headdim, int HeaddimV, bool Is_causal, bool Use_mask, bool Use_additive_mask, bool Use_attn_bias, int WaveM = 32, int BlockN = 64>
void run_mha_fwd_attnmask_portable_(Flash_fwd_params_attnmask &params, hipStream_t stream) {
    static_assert(Headdim == HeaddimV,
                  "attnmask keeps d_value == d, so HeaddimV must equal Headdim");

    static_assert(WaveM == 16 || WaveM == 32);
    constexpr int kBlockM = 64;
    constexpr int kBlockN = BlockN;
    static_assert(BlockN == 64 || BlockN == 128);
    using Kernel_traits = Flash_fwd_kernel_traits<Headdim, Headdim, kBlockM, kBlockN, 32, WaveM, 32, 2, false, false, T>;
    auto& instance = DeviceProperties<Kernel_traits, FAFUNC::FORWARD>::GetInstance();
    params.cu_count = instance.cu_count;
    // Separate Q/K/V staging requires the legacy LDS footprint.
    size_t smem_size = instance.lds_size;

    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h, params.b);

    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_dropout = params.p_dropout > 0.0f;
    const bool return_softmax = params.p_ptr != nullptr;
    const bool has_alibi = params.alibi_slopes_ptr != nullptr;
    const bool is_swa = (params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal;

    BOOL_SWITCH(is_dropout, IsDropout, [&] {
        BOOL_SWITCH(is_even_MN, IsEvenMN, [&] {
            BOOL_SWITCH(return_softmax, ReturnSoftmax, [&] {
                BOOL_SWITCH(has_alibi, HasAlibi, [&] {
                    BOOL_SWITCH(is_swa, IsLocal, [&] {
                        LAYOUT_SWITCH(params.layout, [&] {
                            auto kernel = &flash_fwd_attnmask_kernel<Kernel_traits, IsDropout, Is_causal, IsLocal && !Is_causal, IsEvenMN, ReturnSoftmax, HasAlibi, Layout, Use_mask, Use_additive_mask, Use_attn_bias>;
                            if (smem_size >= 64 * 1024) {
                                HIP_CHECK(hipFuncSetAttribute(
                                    (const void*)(kernel),
                                    hipFuncAttributeMaxDynamicSharedMemorySize, smem_size));
                            }
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                        });
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN,
         bool Return_softmax, bool Has_alibi, int Layout, bool Use_mask, bool Use_additive_mask, bool Use_attn_bias,
         typename PrefetchConfig = AttnMaskDefaultConfig<Kernel_traits::kWaveM>>
__global__ void __launch_bounds__(256, 1) flash_fwd_attnmask_gfx936_kernel(Flash_fwd_params_attnmask params) {
    static_assert(!(Is_causal && Is_local));
    const int warp_id = __builtin_amdgcn_readfirstlane(int(threadIdx.x) / 64);
    flash::compute_attn_attnmask_gfx936<Kernel_traits, /*Is_training=*/true, Is_dropout, Is_causal, Is_local, Is_even_MN, Return_softmax, Has_alibi, Layout, Use_mask, Use_additive_mask, Use_attn_bias, Flash_fwd_params_attnmask, PrefetchConfig>(params);
}

template<typename T, int Headdim, int HeaddimV, bool Is_causal, bool Use_mask, bool Use_additive_mask, bool Use_attn_bias>
// gfx936 matrix-load path for head dimensions >= 128 and long sequences.
void run_mha_fwd_attnmask_gfx936_(Flash_fwd_params_attnmask &params, hipStream_t stream) {
    static_assert(Headdim == HeaddimV,
                  "attnmask keeps d_value == d, so HeaddimV must equal Headdim");
    constexpr int kBlockM = 128;
    constexpr int kBlockN = 64;
    using Kernel_traits = Flash_fwd_kernel_traits<Headdim, Headdim, kBlockM, kBlockN, 32, 32, 32, 2, false, false, T>;
    auto& instance = DeviceProperties<Kernel_traits, FAFUNC::FORWARD>::GetInstance();
    params.cu_count = instance.cu_count;
    size_t smem_size = instance.lds_size;

    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h, params.b);
    if constexpr (Is_causal) {
        // The 128x64 tile uses LPT; pairing requires 128x128.
        grid = dim3(params.h, params.b, num_m_block);
    }

    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_dropout = params.p_dropout > 0.0f;
    const bool return_softmax = params.p_ptr != nullptr;
    const bool has_alibi = params.alibi_slopes_ptr != nullptr;
    const bool is_swa = (params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal;

    BOOL_SWITCH(is_dropout, IsDropout, [&] {
        BOOL_SWITCH(is_even_MN, IsEvenMN, [&] {
            BOOL_SWITCH(return_softmax, ReturnSoftmax, [&] {
                BOOL_SWITCH(has_alibi, HasAlibi, [&] {
                    BOOL_SWITCH(is_swa, IsLocal, [&] {
                        LAYOUT_SWITCH(params.layout, [&] {
                            auto kernel = &flash_fwd_attnmask_gfx936_kernel<Kernel_traits, IsDropout, Is_causal, IsLocal && !Is_causal, IsEvenMN, ReturnSoftmax, HasAlibi, Layout, Use_mask, Use_additive_mask, Use_attn_bias>;
                            // Fixed-length D128 inference uses Packed for both Wave16 and Wave32.
                            if constexpr (Headdim == 128 && Use_mask && !Use_additive_mask && !Use_attn_bias &&
                                          !IsDropout && !IsLocal && !ReturnSoftmax && !HasAlibi && Layout == 1) {
                                if (params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr &&
                                    params.s_aux_ptr == nullptr && params.softcap == 0.f && params.h == params.h_k) {
                                    kernel = &flash_fwd_attnmask_gfx936_kernel<Kernel_traits, IsDropout, Is_causal,
                                        false, IsEvenMN, false, false, Layout, true, false, false,
                                        AttnMaskPackedPrefetchConfig<>>;
                                }
                            }
                            if (smem_size >= 64 * 1024) {
                                HIP_CHECK(hipFuncSetAttribute((const void*)(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, smem_size));
                            }
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                        });
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_Varlen,
         bool Needs_extra_mask, bool Return_softmax, bool Has_alibi, int Layout,
         bool Use_mask, bool Use_additive_mask, bool Use_attn_bias>
__global__ void __launch_bounds__(256, flash_fwd_gfx938_min_blocks_per_cu<Kernel_traits>()) flash_fwd_attnmask_gfx938_kernel(Flash_fwd_params_attnmask params) {
#if defined(__gfx938__) || defined(__gfx946__)
    static_assert(!(Is_causal && Is_local));
    constexpr bool Do_lpt = Is_causal;
    const int bidh = Do_lpt ? blockIdx.x : blockIdx.y;
    const int bidb = Do_lpt ? blockIdx.y : blockIdx.z;
    const int warp_id = __builtin_amdgcn_readfirstlane(int(threadIdx.x) / 64);
    const int m_block = Do_lpt ? gridDim.z - 1 - blockIdx.z : blockIdx.x;
    flash::compute_attn_mha_attnmask_1rowblock_gfx938<Kernel_traits, /*Is_training=*/true, Is_dropout, Is_causal, Is_local, Is_even_MN, true/*Is_even_K*/, Is_Varlen, Needs_extra_mask, Return_softmax, Has_alibi, Layout, Use_mask, Use_additive_mask, Use_attn_bias>(params, bidb, bidh, m_block, warp_id);
#endif
}

template<typename T, int Headdim, int HeaddimV, bool Is_causal, bool Use_mask, bool Use_additive_mask, bool Use_attn_bias>
void run_mha_fwd_attnmask_gfx938_(Flash_fwd_params_attnmask &params, hipStream_t stream) {
    static_assert(Headdim == HeaddimV,
                  "attnmask keeps d_value == d, so HeaddimV must equal Headdim");
    // The gfx938 mls_ds QK/PV kernels currently implement headdim 128/192.
    static_assert(Headdim >= 128, "gfx938 attnmask path requires headdim >= 128");
    constexpr int kBlockM = 128;
    constexpr int kBlockN = 128;
    using Kernel_traits = Flash_fwd_kernel_traits<Headdim, Headdim, kBlockM, kBlockN, 32, 32, 32, 2, false, false, T>;
    auto& instance = DeviceProperties<Kernel_traits, FAFUNC::FORWARD, true/*MLS_Enabled*/>::GetInstance();
    params.cu_count = instance.cu_count;
    size_t smem_size = instance.lds_size;
    const bool is_swa = ((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal);

    int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.h, params.b);
    if constexpr (Is_causal) {
        grid = dim3(params.h, params.b, num_m_block);
    }

    const bool is_varlen = params.cu_seqlens_q != nullptr && params.cu_seqlens_k != nullptr;
    const bool is_even_MN = !is_varlen && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_dropout = params.p_dropout > 0.0f;
    const bool return_softmax = params.p_ptr != nullptr;
    const bool has_alibi = params.alibi_slopes_ptr != nullptr;
    const bool needs_extra_mask = !is_even_MN && (!is_varlen || params.cu_seqlens_q != params.cu_seqlens_k);

    BOOL_SWITCH(is_dropout, IsDropout, [&] {
        BOOL_SWITCH(is_even_MN, IsEvenMN, [&] {
            BOOL_SWITCH(is_varlen, IsVarlen, [&] {
                BOOL_SWITCH(is_swa, IsLocal, [&] {
                    BOOL_SWITCH(has_alibi, HasAlibi, [&] {
                        LAYOUT_SWITCH(params.layout, [&] {
                            BOOL_SWITCH(return_softmax, ReturnSoftmax, [&] {
                                BOOL_SWITCH(needs_extra_mask, NeedsExtraMask, [&] {
                                    auto kernel = &flash_fwd_attnmask_gfx938_kernel<Kernel_traits, IsDropout, Is_causal, IsLocal && !Is_causal, IsEvenMN, IsVarlen, NeedsExtraMask, ReturnSoftmax, HasAlibi, Layout, Use_mask, Use_additive_mask, Use_attn_bias>;
                                    if (smem_size >= 64 * 1024) {
                                        HIP_CHECK(hipFuncSetAttribute((const void*)(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, smem_size));
                                    }
                                    kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                                });
                            });
                        });
                    });
                });
            });
        });
    });
}

// Select the architecture at runtime and mask mode at compile time.
template<typename T, int Headdim, int HeaddimV, bool Is_causal, bool Use_mask, bool Use_additive_mask, bool Use_attn_bias>
void run_mha_fwd_attnmask_impl_(Flash_fwd_params_attnmask &params, hipStream_t stream) {
    static_assert(Headdim == HeaddimV,
                  "attnmask keeps d_value == d, so HeaddimV must equal Headdim");
    // Runtime architecture selection keeps the host grid and device kernel consistent.
    // Specialized paths require D>=128; smaller heads use the generic path.
    {
        const int arch_id = attnmask_arch_id();
        if (arch_id == 936 || arch_id == 938) {
            if constexpr (Headdim == 32 && Use_additive_mask && Use_attn_bias && !Use_mask && !Is_causal) {
                if (params.seqlen_q == 49 && params.seqlen_k == 49 && params.layout == 1 &&
                    params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr &&
                    params.p_dropout == 0.f && params.p_ptr == nullptr &&
                    params.alibi_slopes_ptr == nullptr && params.s_aux_ptr == nullptr &&
                    params.softcap == 0.f && params.window_size_left < 0 &&
                    params.window_size_right < 0) {
                    run_mha_fwd_attnmask_s49_<T, true>(params, stream);
                    return;
                }
            }
        }
        if (arch_id == 936) {
            if constexpr (Headdim >= 128) {
                // Short sequences use the portable tile to keep enough CTAs active.
                const int matrix_load_min_seqlen = Is_causal ? 1024 : 768;
                if (params.seqlen_q >= matrix_load_min_seqlen) {
                    if constexpr (Headdim == 128 && !Is_causal) {
                        // A 64-row tile increases parallelism on small inference grids.
                        const uint64_t row_ctas = static_cast<uint64_t>(params.b) * params.h *
                            ((params.seqlen_q + 127) / 128);
                        if (row_ctas <= 64 && params.p_dropout == 0.f &&
                            params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr) {
                            run_mha_fwd_attnmask_portable_<T, Headdim, HeaddimV, Is_causal,
                                Use_mask, Use_additive_mask, Use_attn_bias, 16>(params, stream);
                            return;
                        }
                    }
                    run_mha_fwd_attnmask_gfx936_<T, Headdim, HeaddimV, Is_causal, Use_mask, Use_additive_mask, Use_attn_bias>(params, stream);
                    return;
                }
            }
        } else if (arch_id >= 938) {
            // Avoid instantiating the gfx938 launcher for D<128.
            if constexpr (Headdim >= 128) {
                run_mha_fwd_attnmask_gfx938_<T, Headdim, HeaddimV, Is_causal, Use_mask, Use_additive_mask, Use_attn_bias>(params, stream);
                return;
            }
        }
    }
    // gfx936 FP16/BF16 use Wave16 prefetch; other architectures retain Wave32.
    if constexpr (std::is_same_v<T, Float16> || std::is_same_v<T, BFloat16>) {
        if (attnmask_arch_id() == 936) {
            if constexpr (Headdim == 64 && Use_mask && !Use_additive_mask && !Use_attn_bias && !Is_causal) {
                const uint64_t row_ctas = static_cast<uint64_t>(params.b) * params.h *
                    ((params.seqlen_q + 63) / 64);
                // Wider KV tiles amortize iteration overhead on small aligned grids.
                if (params.seqlen_k >= 256 && params.seqlen_k % 128 == 0 &&
                    params.seqlen_q % 64 == 0 && row_ctas <= 256) {
                    run_mha_fwd_attnmask_portable_<T, Headdim, HeaddimV, Is_causal,
                        Use_mask, Use_additive_mask, Use_attn_bias, 16, 128>(params, stream);
                    return;
                }
            }
            run_mha_fwd_attnmask_portable_<T, Headdim, HeaddimV, Is_causal, Use_mask, Use_additive_mask, Use_attn_bias, 16>(params, stream);
            return;
        }
    }
    run_mha_fwd_attnmask_portable_<T, Headdim, HeaddimV, Is_causal, Use_mask, Use_additive_mask, Use_attn_bias>(params, stream);
}

// Resolve mask flags from params; only D32 instantiates bias/additive modes.
template<typename T, int Headdim, int HeaddimV, bool Is_causal>
void run_mha_fwd_attnmask_mode_(Flash_fwd_params_attnmask &params, hipStream_t stream) {
    if constexpr (Headdim <= 32) {
        const bool use_mask = params.mask_ptr != nullptr;
        const bool use_additive_mask = params.additive_mask_ptr != nullptr;
        const bool use_attn_bias = params.attn_bias_ptr != nullptr;
        if (use_additive_mask && use_attn_bias) {
            run_mha_fwd_attnmask_impl_<T, Headdim, HeaddimV, Is_causal, false, true, true>(params, stream);
        } else if (use_attn_bias) {
            run_mha_fwd_attnmask_impl_<T, Headdim, HeaddimV, Is_causal, false, false, true>(params, stream);
        } else if (use_mask) {
            run_mha_fwd_attnmask_impl_<T, Headdim, HeaddimV, Is_causal, true, false, false>(params, stream);
        } else {
            printf("\x1b[31mattnmask head_dim %d needs mask_ptr, additive_mask_ptr or attn_bias_ptr\033[0m\n", Headdim);
            std::abort();
        }
    } else {
        const bool use_mask = params.mask_ptr != nullptr;
        if (use_mask) {
            run_mha_fwd_attnmask_impl_<T, Headdim, HeaddimV, Is_causal, true, false, false>(params, stream);
        } else {
            printf("\x1b[31mattnmask head_dim %d only implements the explicit mask path\033[0m\n", Headdim);
            std::abort();
        }
    }
}

// Resolve causal and mask mode from params.
template<typename T, int Headdim, int HeaddimV>
void run_mha_fwd_attnmask_(Flash_fwd_params_attnmask &params, hipStream_t stream) {
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        run_mha_fwd_attnmask_mode_<T, Headdim, HeaddimV, Is_causal>(params, stream);
    });
}
