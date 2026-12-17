/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 ******************************************************************************/

#pragma once

#include <cstdlib>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Functions.h>
#include <c10/cuda/CUDAException.h>
#include <c10/core/GradMode.h>
#include "static_switch.h"
#include "flash.h"
#include "flash_fwd_kernel.h"

// Determine if the architecture supports FLASH and define a macro to handle parameter modifiers
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define ARCH_SUPPORTS_FLASH
#define KERNEL_PARAM_MODIFIER __grid_constant__
#else
#define KERNEL_PARAM_MODIFIER
#endif

#if defined(HCU_ASM)
    #define ARCH_SUPPORTS_FLASH
#endif

#if (defined(__gfx936__)||defined(__gfx938__)||defined(__gfx92a__))
    #define ARCH_AFTER_936
#endif

#if (defined(__gfx938__)||defined(__gfx92a__))
    #define ARCH_AFTER_938
#endif

// Define a macro for unsupported architecture handling to centralize the error message
#define FLASH_UNSUPPORTED_ARCH printf("FATAL: FlashAttention requires building with sm version sm80-sm90, but was built for < 8.0!");

static const int small_seq = get_env_("FLASH_ATTENTION_SMALL_SEQ");
static const bool fast_softmax = get_env_("FLASH_ATTENTION_FAST_SOFTMAX");
static const bool is_training = at::GradMode::is_enabled();

static const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

template<typename Base>
struct Flash_fwd_d256_steady_traits : Base {
    static constexpr bool kTuneD256Steady = true;
};

template<typename Base, bool InlineRetry = false>
struct Flash_fwd_fixed_shift_guard_traits : Base {
    static constexpr bool kFixedShiftGuard = true;
    static constexpr bool kFixedShiftInlineRetry = InlineRetry;
    using FixedShiftFallbackTraits = Base;
};

template<typename Base>
struct Flash_fwd_fixed_shift_retry_traits : Base {
    static constexpr bool kFixedShiftRetry = true;
};

template<int HeadDim, typename Element, bool CheckTinyValues = false>
static __global__ __launch_bounds__(256)
void flash_fwd_fixed_shift_bounds(const Flash_fwd_params params, float* partial) {
    static_assert(HeadDim == 128 || HeadDim == 256);
    constexpr int kColsPerLane = HeadDim / 8;
    constexpr int kKeyTile = flash::FixedShiftWorkspaceLayout::kKeyTile;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int bidb = blockIdx.z, kvhead = blockIdx.y;
    const flash::BlockInfo<true> info(params, bidb);
    using index_t = Flash_fwd_params::index_t;
    const index_t kb = info.k_offset(params.k_batch_stride, params.k_row_stride, bidb)
        + index_t(kvhead) * params.k_head_stride;
    const index_t vb = info.k_offset(params.v_batch_stride, params.v_row_stride, bidb)
        + index_t(kvhead) * params.v_head_stride;
    const auto k = reinterpret_cast<const Element*>(params.k_ptr) + kb;
    const auto v = reinterpret_cast<const Element*>(params.v_ptr) + vb;
    float max_k2 = 0.f, max_v = 0.f;
    bool tiny_v = false;
    #pragma unroll
    for (int ri = 0; ri < kKeyTile / 32; ++ri) {
        const int row = int(blockIdx.x) * kKeyTile + tid / 8 + ri * 32;
        float k2 = 0.f;
        if (row < info.actual_seqlen_k) {
            #pragma unroll
            for (int ci = 0; ci < kColsPerLane; ++ci) {
                const int col = (tid & 7) * kColsPerLane + ci;
                const float x = float(k[index_t(row) * params.k_row_stride + col]);
                const auto raw_v = v[index_t(row) * params.v_row_stride + col];
                const float y = float(raw_v);
                if constexpr (CheckTinyValues) {
                    const unsigned magnitude = __builtin_bit_cast(uint16_t, raw_v) & 0x7fffu;
                    tiny_v |= magnitude != 0 && magnitude < 0x3480u;  // BF16 2^-22
                }
                k2 = isfinite(x) ? k2 + x * x : INFINITY;
                max_v = isfinite(y) ? fmaxf(max_v, fabsf(y)) : INFINITY;
            }
        }
        #pragma unroll
        for (int delta = 4; delta >= 1; delta >>= 1) k2 += __shfl_xor(k2, delta, 64);
        max_k2 = fmaxf(max_k2, k2);
    }
    #pragma unroll
    for (int delta = 32; delta >= 1; delta >>= 1) {
        max_k2 = fmaxf(max_k2, __shfl_xor(max_k2, delta, 64));
        max_v = fmaxf(max_v, __shfl_xor(max_v, delta, 64));
    }
    bool any_tiny = false;
    if constexpr (CheckTinyValues) {
        any_tiny = __syncthreads_or(tiny_v);
    }
    __shared__ float reduce[8];
    if (lane == 0) { reduce[2 * wave] = max_k2; reduce[2 * wave + 1] = max_v; }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            max_k2 = fmaxf(max_k2, reduce[2 * i]);
            max_v = fmaxf(max_v, reduce[2 * i + 1]);
        }
        const int64_t out = ((int64_t(bidb) * params.h_k + kvhead) * gridDim.x + blockIdx.x) * 2;
        partial[out] = max_k2;
        partial[out + 1] = any_tiny ? -max_v : max_v;
    }
}

template<int HeadDim>
static __global__ __launch_bounds__(256)
void flash_fwd_check_bf16_score_range(Flash_fwd_params p, const float* partial, float* flags) {
    __shared__ flash::Bf16ScoreRangeScratch scratch;
    const int batch = blockIdx.z, head = blockIdx.y;
    const int q_start = int(blockIdx.x) * flash::FixedShiftWorkspaceLayout::kQueryTile;
    const bool safe = flash::classify_bf16_score_range<HeadDim>(p, partial, batch, head, q_start, scratch);
    if (threadIdx.x == 0) {
        const int64_t flag_index = (int64_t(batch) * p.h + head) * gridDim.x + blockIdx.x;
        flags[flag_index] = safe;
    }
}
// Use a macro to clean up kernel definitions
#define DEFINE_FLASH_FORWARD_KERNEL(kernelName, ...) \
template<typename Kernel_traits, __VA_ARGS__> \
__launch_bounds__(Kernel_traits::kNThreads) \
__global__ void kernelName(KERNEL_PARAM_MODIFIER const Flash_fwd_params params)

DEFINE_FLASH_FORWARD_KERNEL(flash_fwd_kernel, bool Is_dropout, bool Is_causal, bool Is_local, bool Has_alibi, bool Is_even_MN, bool Is_even_K, bool Is_softcap, bool Return_softmax) {
    #if defined(ARCH_SUPPORTS_FLASH)
        static_assert(!(Is_causal && Is_local)); // Enforce constraints
        #if defined(ARCH_AFTER_936)
            if constexpr ((Kernel_traits::kHeadDim%32==0&&Kernel_traits::kHeadDim<128)||Kernel_traits::kHeadDim%128==0){/*do nothing*/}
            else flash::compute_attn<Kernel_traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>(params);
        #else
            flash::compute_attn<Kernel_traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>(params);
        #endif
    #else
        FLASH_UNSUPPORTED_ARCH
    #endif
}
DEFINE_FLASH_FORWARD_KERNEL(flash_fwd_kernel_16x64, bool Is_dropout, bool Is_causal, bool Is_local, bool Has_alibi, bool Is_even_MN, bool Is_even_K, bool Is_softcap, bool Return_softmax) {
    #if defined(__gfx928__)
        static_assert(!(Is_causal && Is_local)); // Enforce constraints
        flash::compute_attn_16x64<Kernel_traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>(params);
    #else
        FLASH_UNSUPPORTED_ARCH
    #endif
}
DEFINE_FLASH_FORWARD_KERNEL(flash_fwd_kernel_16x64_prefetch, bool Is_dropout, bool Is_causal, bool Is_local, bool Has_alibi, bool Is_even_MN, bool Is_even_K, bool Is_softcap, bool Return_softmax) {
    #if defined(ARCH_AFTER_936)
        static_assert(!(Is_causal && Is_local)); // Enforce constraints
        flash::compute_attn_16x64_prefetch<Kernel_traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>(params);
    #else
        FLASH_UNSUPPORTED_ARCH
    #endif
}

DEFINE_FLASH_FORWARD_KERNEL(flash_fwd_kernel_16x64_prefetch_fp8, bool Is_dropout, bool Is_causal, bool Is_local, bool Has_alibi, bool Is_even_MN, bool Is_even_K, bool Is_softcap, bool Return_softmax) {
    #if defined(ARCH_AFTER_938)
        static_assert(!(Is_causal && Is_local)); // Enforce constraints
        flash::compute_attn_16x64_prefetch_fp8<Kernel_traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>(params);
    #else
        FLASH_UNSUPPORTED_ARCH
    #endif
}

DEFINE_FLASH_FORWARD_KERNEL(flash_fwd_kernel_16x64_prefetch_padding_mask, bool Is_dropout, bool Is_causal, bool Is_local, bool Has_alibi, bool Is_even_MN, bool Is_even_K, bool Is_softcap, bool Return_softmax) {
    #if defined(ARCH_AFTER_936)
        static_assert(!(Is_causal && Is_local)); // Enforce constraints
        flash::compute_attn_16x64_prefetch_padding_mask<Kernel_traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>(params);
    #else
        FLASH_UNSUPPORTED_ARCH
    #endif
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd(Flash_fwd_params &params, cudaStream_t stream) {
    static_assert(Kernel_traits::Share_Q_K_smem, "Share_Q_K_smem must be true");
    constexpr size_t smem_size = Kernel_traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;//2
    dim3 grid;
    if (Is_causal||(params.seqlen_q>8192&&params.h==40))grid=dim3(params.h, params.b,num_m_block);
    else grid=dim3(num_m_block,params.h, params.b);
    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool return_softmax = params.p_ptr != nullptr;
    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        EVENK_SWITCH(is_even_K, IsEvenKConst, [&] {
            LOCAL_SWITCH((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal, Is_local, [&] {
                BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                    ALIBI_SWITCH(params.alibi_slopes_ptr != nullptr, Has_alibi, [&] {
                        SOFTCAP_SWITCH(params.softcap > 0.0, Is_softcap, [&] {
                            auto kernel = &flash_fwd_kernel<Kernel_traits, Is_dropout && !Is_softcap, Is_causal, Is_local && !Is_causal, Has_alibi, IsEvenMNConst && IsEvenKConst && !Is_local && !ReturnSoftmaxConst && Kernel_traits::kHeadDim <= 128, IsEvenKConst, Is_softcap, ReturnSoftmaxConst && Is_dropout && !Is_softcap>;
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                        });
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_16x64(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr size_t smem_size = Kernel_traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;//2
    dim3 grid;
    if (Is_causal||(params.seqlen_q>8192&&params.h==40))grid=dim3(params.h, params.b,num_m_block);
    else grid=dim3(num_m_block,params.h, params.b);
    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool return_softmax = params.p_ptr != nullptr;
    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        EVENK_SWITCH(is_even_K, IsEvenKConst, [&] {
            LOCAL_SWITCH((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal, Is_local, [&] {
                BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                    ALIBI_SWITCH(params.alibi_slopes_ptr != nullptr, Has_alibi, [&] {
                        SOFTCAP_SWITCH(params.softcap > 0.0, Is_softcap, [&] {
                            auto kernel = &flash_fwd_kernel_16x64<Kernel_traits, Is_dropout && !Is_softcap, Is_causal, Is_local && !Is_causal, Has_alibi, IsEvenMNConst && IsEvenKConst && !Is_local && !ReturnSoftmaxConst && Kernel_traits::kHeadDim <= 128, IsEvenKConst, Is_softcap, ReturnSoftmaxConst && Is_dropout && !Is_softcap>;
                            // printf("smem_size = %d, CTAs per SM = %d\n", int(smem_size), ctas_per_sm);
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                        });
                    });
                });
            });
        });
    });
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_16x64_prefetch(Flash_fwd_params &params, cudaStream_t stream) {
    static_assert(Kernel_traits::Share_Q_K_smem, "Share_Q_K_smem must be true");
    constexpr size_t smem_size = Kernel_traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;//2
    dim3 grid;
    if constexpr(Is_causal)grid=dim3(params.h, params.b,num_m_block);
    else grid=dim3(num_m_block,params.h, params.b);
    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool return_softmax = params.p_ptr != nullptr;
    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        EVENK_SWITCH(is_even_K, IsEvenKConst, [&] {
            // constexpr static bool IsEvenKConst = true;
            LOCAL_SWITCH((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal, Is_local, [&] {
                // constexpr static bool Is_local = false;
                BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                    // constexpr static bool ReturnSoftmaxConst = true;
                    ALIBI_SWITCH(params.alibi_slopes_ptr != nullptr, Has_alibi, [&] {
                        // constexpr static bool Has_alibi = false;
                        SOFTCAP_SWITCH(params.softcap > 0.0, Is_softcap, [&] {
                            // constexpr static bool Is_softcap = false;
                            auto kernel = &flash_fwd_kernel_16x64_prefetch<Kernel_traits, Is_dropout && !Is_softcap, Is_causal, Is_local && !Is_causal, Has_alibi, IsEvenMNConst && IsEvenKConst && !Is_local && !ReturnSoftmaxConst && Kernel_traits::kHeadDim <= 128, IsEvenKConst, Is_softcap, ReturnSoftmaxConst && Is_dropout && !Is_softcap>;
                            // printf("smem_size = %d, CTAs per SM = %d\n", int(smem_size), ctas_per_sm);
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                        });
                    });
                });
            });
        });
    });
}

template<typename Traits, bool Is_dropout, bool Is_causal, bool CheckExtendedScoreRange>
void launch_flash_fwd_fixed_shift(Flash_fwd_params &params, cudaStream_t stream) {
    using Layout = flash::FixedShiftWorkspaceLayout;
    static_assert(Traits::kBlockM == Layout::kQueryTile);
    // The D256 noncausal kernel can classify and retry a tile within the same launch.
    // The causal kernel keeps its separately tuned retry launch.
    constexpr bool kInlineClassification = CheckExtendedScoreRange && Traits::kHeadDim == 256 && !Is_causal;
    constexpr bool kSeparateScoreCheck = CheckExtendedScoreRange && !kInlineClassification;
    constexpr bool kSeparateRetry = !kInlineClassification
        && (Traits::kHeadDim == 256 || std::is_same_v<typename Traits::Element, hytlass::half_t>);

    const Layout layout(params);
    const int64_t score_offset = layout.score_offset(kSeparateRetry);
    const int64_t scratch_count = score_offset + (kSeparateScoreCheck ? layout.query_tile_count : 0);
    auto scratch = at::empty({scratch_count}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    auto* ptr = scratch.data_ptr<float>();
    const dim3 bound_grid(layout.key_tiles, params.h_k, params.b);
    flash_fwd_fixed_shift_bounds<Traits::kHeadDim, typename Traits::Element, CheckExtendedScoreRange>
        <<<bound_grid, 256, 0, stream>>>(params, ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if constexpr (kSeparateScoreCheck) {
        const dim3 score_grid(layout.query_tiles, params.h, params.b);
        flash_fwd_check_bf16_score_range<Traits::kHeadDim><<<score_grid, 256, 0, stream>>>(
            params, ptr, ptr + score_offset);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    Flash_fwd_params guarded = params;
    guarded.oaccum_ptr = ptr;
    using GuardBase = std::conditional_t<kInlineClassification, Flash_fwd_d256_steady_traits<Traits>, Traits>;
    using GuardTraits = Flash_fwd_fixed_shift_guard_traits<GuardBase, kInlineClassification>;
    run_flash_fwd_16x64_prefetch<GuardTraits, Is_dropout, Is_causal>(guarded, stream);
    if constexpr (kSeparateRetry) {
        run_flash_fwd_16x64_prefetch<Flash_fwd_fixed_shift_retry_traits<Traits>, Is_dropout, Is_causal>(guarded, stream);
    }
}

template<typename Traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_fixed_shift_guarded(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr bool kCanClassifyBf16 = (Traits::kHeadDim == 128 || Traits::kHeadDim == 256)
        && !Is_dropout && std::is_same_v<typename Traits::Element, hytlass::bfloat16_t>;
    if constexpr (kCanClassifyBf16) {
        if (get_device_name() == "gfx936"
            && flash::can_classify_bf16_score_range<Traits::kHeadDim, Is_causal>(params)) {
            launch_flash_fwd_fixed_shift<Traits, Is_dropout, Is_causal, true>(params, stream);
            return;
        }
    }
    launch_flash_fwd_fixed_shift<Traits, Is_dropout, Is_causal, false>(params, stream);
}

template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_16x64_prefetch_fp8(Flash_fwd_params &params, cudaStream_t stream) {
    static_assert(Kernel_traits::Share_Q_K_smem, "Share_Q_K_smem must be true");
    constexpr size_t smem_size = Kernel_traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;//2
    dim3 grid;
    if constexpr(Is_causal)grid=dim3(params.h, params.b,num_m_block);
    else grid=dim3(num_m_block,params.h, params.b);
    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool return_softmax = params.p_ptr != nullptr;
    // printf("%d,%d\n",Is_causal, is_even_MN);
    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        EVENK_SWITCH(is_even_K, IsEvenKConst, [&] {
            LOCAL_SWITCH((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal, Is_local, [&] {
                BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                    ALIBI_SWITCH(params.alibi_slopes_ptr != nullptr, Has_alibi, [&] {
                        SOFTCAP_SWITCH(params.softcap > 0.0, Is_softcap, [&] {
                            constexpr bool ReturnSoftmaxConst = false;
                            auto kernel = &flash_fwd_kernel_16x64_prefetch_fp8<Kernel_traits, Is_dropout && !Is_softcap, Is_causal, Is_local && !Is_causal, Has_alibi, IsEvenMNConst && IsEvenKConst && !Is_local && !ReturnSoftmaxConst && Kernel_traits::kHeadDim <= 128, IsEvenKConst, Is_softcap, ReturnSoftmaxConst && Is_dropout && !Is_softcap>;
                                // printf("smem_size = %d, CTAs per SM = %d\n", int(smem_size), ctas_per_sm);
                                kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                                C10_CUDA_KERNEL_LAUNCH_CHECK();
                        });
                    });
                });
            });
        });
    });
}





template<typename Kernel_traits, bool Is_dropout, bool Is_causal>
void run_flash_fwd_16x64_prefetch_padding_mask(Flash_fwd_params &params, cudaStream_t stream) {
    static_assert(Kernel_traits::Share_Q_K_smem, "Share_Q_K_smem must be true");
    constexpr size_t smem_size = Kernel_traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;//2
    dim3 grid;
    if constexpr(Is_causal)grid=dim3(params.h, params.b,num_m_block);
    else grid=dim3(num_m_block,params.h, params.b);
    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    const bool is_even_K = params.d == Kernel_traits::kHeadDim;
    const bool return_softmax = params.p_ptr != nullptr;
    // BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        constexpr static bool IsEvenMNConst = false;
        EVENK_SWITCH(is_even_K, IsEvenKConst, [&] {
            LOCAL_SWITCH((params.window_size_left >= 0 || params.window_size_right >= 0) && !Is_causal, Is_local, [&] {
                BOOL_SWITCH(return_softmax, ReturnSoftmaxConst, [&] {
                    ALIBI_SWITCH(params.alibi_slopes_ptr != nullptr, Has_alibi, [&] {
                        SOFTCAP_SWITCH(params.softcap > 0.0, Is_softcap, [&] {
                            auto kernel = &flash_fwd_kernel_16x64_prefetch_padding_mask<Kernel_traits, Is_dropout && !Is_softcap, Is_causal, Is_local && !Is_causal, Has_alibi, IsEvenMNConst && IsEvenKConst && !Is_local && !ReturnSoftmaxConst && Kernel_traits::kHeadDim <= 128, IsEvenKConst, Is_softcap, ReturnSoftmaxConst && Is_dropout && !Is_softcap>;
                            // printf("smem_size = %d, CTAs per SM = %d\n", int(smem_size), ctas_per_sm);
                            kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                        });
                    });
                });
            });
        });
    // });
}


template<typename T, bool Is_causal>
void run_mha_fwd_hdim32(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 32;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (get_device_name() == "gfx936" || get_device_name() == "gfx938"|| get_device_name() == "gfx92a") {
            run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits_dim64<Headdim, 128, 64, 4, T>, Is_dropout, Is_causal>(params, stream);
        } else {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 32, 4, false, true, T>, Is_dropout, Is_causal>(params, stream);
        }
    });
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim64(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 64;
    int seq=small_seq;
    if(seq==1)seq=128;
    if(seq>0&&params.seqlen_q>seq)params.seqlen_q=seq;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (get_device_name() == "gfx936" || get_device_name() == "gfx938"|| get_device_name() == "gfx92a") {
            int mblocks = (params.seqlen_q + 64 - 1) / 64;
            if (params.seqlen_q <= 64||params.h * params.b * mblocks< 4*sm_count||seq>0) {
                run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits_dim64<Headdim, 64, 64, 4, T>, Is_dropout, Is_causal>(params, stream);
            } else {
                run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits_dim64<Headdim, Is_dropout ? 128 : 256, 64, 4, T>, Is_dropout, Is_causal>(params, stream);
            }
        } else {
            run_flash_fwd_16x64<Flash_fwd_kernel_16x64_traits<Headdim, 256, 64, 4, /*Is_Q_use_smem_=*/false, /*Share_K_V_smem_=*/false, T>, Is_dropout, Is_causal>(params, stream);
        }
    });
}
template<typename T, bool Is_causal>
void run_mha_fwd_padding_mask_hdim64(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 64;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (get_device_name() == "gfx936" || get_device_name() == "gfx938"|| get_device_name() == "gfx92a")  {
            run_flash_fwd_16x64_prefetch_padding_mask<Flash_fwd_kernel_16x64_prefetch_traits_dim64<Headdim, 128, 64, 4, T>, Is_dropout, Is_causal>(params, stream);
        }
        else {
            run_flash_fwd_16x64<Flash_fwd_kernel_16x64_traits<Headdim, 128, 64, 4, /*Is_Q_use_smem_=*/false, /*Share_K_V_smem_=*/false, T>, Is_dropout, Is_causal>(params, stream);
        }
    });
}

// The vision tower uses contiguous [tokens, 16, 72] BF16 matrices.
// Keep the original 96-wide tail predicates and specialize their bounds.
inline bool use_gfx936_vision_d72(const Flash_fwd_params &p) {
    if (p.d != 72 || p.d_value != 72 || p.h != 16 || p.h_k != 16 ||
        p.h_h_k_ratio != 1 || !p.cu_seqlens_q || !p.cu_seqlens_k ||
        !p.is_seqlens_k_cumulative || p.seqlen_q < 128 || p.seqlen_q != p.seqlen_k ||
        p.q_row_stride != 1152 || p.k_row_stride != 1152 ||
        p.v_row_stride != 1152 || p.o_row_stride != 1152 ||
        p.q_head_stride != 72 || p.k_head_stride != 72 ||
        p.v_head_stride != 72 || p.o_head_stride != 72 ||
        p.is_causal || p.window_size_left >= 0 || p.window_size_right >= 0 ||
        p.p_dropout != 1.f || p.p_ptr || p.softcap != 0.f || p.alibi_slopes_ptr ||
        p.leftpad_k || p.seqused_k || p.block_table || p.s_aux_ptr ||
        p.padding_mask || p.blockmask || p.qq_bias_ptr || p.mm_prefix_range_ptr) {
        return false;
    }
    const char *flag = std::getenv("FLASH_ATTN_GFX936_VISION_D72");
    return flag && flag[0] == '1' && flag[1] == '\0' && get_device_name() == "gfx936";
}

template<typename Traits>
__global__ __launch_bounds__(Traits::kNThreads)
void flash_fwd_vision_d72(Flash_fwd_params p) {
#if defined(__gfx936__)
    p.h = p.h_k = 16;
    p.h_h_k_ratio = 1;
    p.d = p.d_value = 72;
    p.q_row_stride = p.k_row_stride = p.v_row_stride = p.o_row_stride = 1152;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 72;
    flash::compute_attn_16x64_prefetch<Traits, false, false, false, false,
                                       false, false, false, false>(p);
#endif
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim96(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 96;
    if constexpr (!Is_causal && std::is_same_v<T, hytlass::bfloat16_t>) {
        if (use_gfx936_vision_d72(params)) {
            using Traits = Flash_fwd_kernel_16x64_prefetch_traits_dim96<Headdim, 128, 64, 4, T, 3>;
            const dim3 grid((params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM,
                            params.h, params.b);
            flash_fwd_vision_d72<Traits><<<grid, Traits::kNThreads, Traits::kSmemSize, stream>>>(params);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (get_device_name() == "gfx936" || get_device_name() == "gfx938"|| get_device_name() == "gfx92a") {
            int mblocks = (params.seqlen_q + 64 - 1) / 64;
            if(params.seqlen_q <= 64||params.h * params.b * mblocks< 4*sm_count){
                run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits_dim96<Headdim, 64, 64, 4, T, 3>, Is_dropout, Is_causal>(params, stream);
            }
            else{
                run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits_dim96<Headdim, 128, 64, 4, T, 3>, Is_dropout, Is_causal>(params, stream);
            }
        } else {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 64, 4, false, true, T>, Is_dropout, Is_causal>(params, stream);
        }
    });
}

template<typename T, bool Is_causal, bool Is_skip_softmax = false>
void run_mha_fwd_hdim128(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 128;
    // printf("run_mha_fwd_hdim128\n");
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (get_device_name() == "gfx936" || get_device_name() == "gfx938"|| get_device_name() == "gfx92a") { 
            int mblocks = (params.seqlen_q + 64 - 1) / 64;
            if (params.seqlen_q <= 64||params.h * params.b * mblocks< 4*sm_count) {
                run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits<Headdim, 64, 64, 4, T, 3, Is_skip_softmax>, Is_dropout, Is_causal>(params, stream);
            } else {
                if constexpr (!Is_skip_softmax) {
                    if(get_device_name() == "gfx92a" && fast_softmax){
                        run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits<Headdim, 128, 64, 4, T, 3, Is_skip_softmax,true>, Is_dropout, Is_causal>(params, stream);
                    }
                    else{
                        using Traits = Flash_fwd_kernel_16x64_prefetch_traits<Headdim, 128, 64, 4, T, 3, false>;
                        run_flash_fwd_fixed_shift_guarded<Traits, Is_dropout, Is_causal>(params, stream);
                    }
                } else {
                    run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits<Headdim, 128, 64, 4, T, 3, Is_skip_softmax>, Is_dropout, Is_causal>(params, stream);
                }
            }
        } else {
            run_flash_fwd_16x64<Flash_fwd_kernel_16x64_traits<Headdim, 128, 64, 4, /*Is_Q_use_smem_=*/true, /*Share_K_V_smem_=*/false, T>, Is_dropout, Is_causal>(params, stream);
        }
    });
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim128_fp8(Flash_fwd_params &params, cudaStream_t stream) {
    using Traits = Flash_fwd_kernel_128x128_traits_fp8<T, hytlass::bfloat16_t>;
    const auto arch = get_device_name();
    TORCH_CHECK(arch == "gfx938" || arch == "gfx92a", "FP8 head dim 128 requires gfx938 or gfx92a");
    run_flash_fwd_16x64_prefetch_fp8<Traits, false, Is_causal>(params, stream);
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim256_fp8(Flash_fwd_params &params, cudaStream_t stream) {
    using Traits = Flash_fwd_kernel_16x64_prefetch_traits_fp8<256, 128, 64, 4, T, hytlass::bfloat16_t, 3>;
    const auto arch = get_device_name();
    TORCH_CHECK(arch == "gfx938" || arch == "gfx92a", "FP8 head dim 256 requires gfx938 or gfx92a");
    run_flash_fwd_16x64_prefetch_fp8<Traits, false, Is_causal>(params, stream);
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim160(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 160;
    auto dprops = at::cuda::getCurrentDeviceProperties();
    bool is_sm8x = dprops->major == 8 && dprops->minor > 0;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 64, 4, false, true, T>, Is_dropout, Is_causal>(params, stream);
    });
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim192(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 192;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 32, 4, false, true, T>, Is_dropout, Is_causal>(params, stream);
    });
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim192_hdim128(Flash_fwd_params &params, cudaStream_t stream) {
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (get_device_name() == "gfx936" || get_device_name() == "gfx938"|| get_device_name() == "gfx92a") {
            run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_mla_traits</*Headdim*/192, 128, 64, 4, T, 3, /*HeaddimV*/128>, Is_dropout, Is_causal>(params, stream);
        }
        else {
            run_flash_fwd_16x64<Flash_fwd_kernel_16x64_traits_MLA</*Headdim*/192, 128, 64, 4, /*Is_Q_use_smem_=*/false, /*Share_K_V_smem_=*/true, T, 128>, Is_dropout, Is_causal>(params, stream);
        }
    });
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim192_hdim128_fp8(Flash_fwd_params &params, cudaStream_t stream) {
    const auto device_name = get_device_name();
    TORCH_CHECK(device_name != "gfx92a",
                "FP8 MLA forward is not supported on gfx92a (Q/K=192, V=128)");
    static constexpr bool Is_FP8 = hute::is_same_v<T, hytlass::float_e4m3_t> || hute::is_same_v<T, hytlass::float_e5m2_t>;
    using T_out = std::conditional_t<!Is_FP8, T, hytlass::bfloat16_t>;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (device_name == "gfx938") {
            run_flash_fwd_16x64_prefetch_fp8<Flash_fwd_kernel_16x64_prefetch_mla_traits_fp8</*Headdim*/192, 128, 64, 4, T,T_out, 3, /*HeaddimV*/128>, Is_dropout, Is_causal>(params, stream);
        }
        else {
            printf("this device is not supoort fp8");
        }
    });
}
template<typename T, bool Is_causal>
void run_mha_fwd_hdim224(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 224;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 64, 4, false, true, T>, Is_dropout, Is_causal>(params, stream);
    });
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim256(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 256;
    using Traits = Flash_fwd_kernel_16x64_prefetch_traits_dim256<Headdim, 128, 64, 4, T, 3>;
    const auto arch = get_device_name();
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        if (arch == "gfx936" || arch == "gfx938" || arch == "gfx92a") {
            if (params.seqlen_q <= 64) {
                run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits_dim256<Headdim, 64, 64, 4, T, 3>, Is_dropout, Is_causal>(params, stream);
            }
            else {
                run_flash_fwd_fixed_shift_guarded<Traits, Is_dropout, Is_causal>(params, stream);
            }
        } else {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 32, 4, false, true, T>, Is_dropout, Is_causal>(params, stream);
        }
    });
}

template<typename T, bool Is_causal>
void run_mha_fwd_hdim512(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 512;
    DROPOUT_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        // constexpr static int Is_dropout = false;
        if (get_device_name() == "gfx936" || get_device_name() == "gfx938"|| get_device_name() == "gfx92a") {
            run_flash_fwd_16x64_prefetch<Flash_fwd_kernel_16x64_prefetch_traits_dim512<Headdim, 64, 64, 4, T, 3>, Is_dropout, Is_causal>(params, stream);
        } else {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 32, 4, false, true, T>, Is_dropout, Is_causal>(params, stream);
        }
    });
}
