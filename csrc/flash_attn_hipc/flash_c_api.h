// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include "numeric_types.h"
#include "config.h"
#include "static_switch.h"
#include "flash_singleton.h"
#include "flash_memory.h"

// When defined, export declarations only; definitions come from the core.
// Undefined keeps the original header-as-implementation behavior.
#ifdef FLASH_C_API_EXTERN_ONLY

void run_mha_fwd(Flash_fwd_params &params, hipStream_t stream, bool force_split_kernel=false);
void run_mha_bwd(Flash_bwd_params &params, hipStream_t stream, const bool configure=false);
void run_mha_fwd_kvcache(Flash_fwd_params &params, hipStream_t stream, bool force_split_kernel=false);

void run_mha_fwd_attnmask(Flash_fwd_params_attnmask &params, hipStream_t stream);
void run_mha_fwd_attnmask_bias(Flash_fwd_params_attnmask &params, hipStream_t stream);
void run_mha_fwd_attnmask_bias_144(Flash_fwd_params_attnmask &params, hipStream_t stream);
void run_mha_fwd_attnmask_additive(Flash_fwd_params_attnmask &params, hipStream_t stream);
void run_mha_fwd_attnmask_additive_144(Flash_fwd_params_attnmask &params, hipStream_t stream);
// Dispatch hook owned by the core.
extern void (*run_mha_fwd_c)(Flash_fwd_params&, hipStream_t, bool);

#else  // !FLASH_C_API_EXTERN_ONLY

// ====================================================================================================================================
//                                                               FWD
// ====================================================================================================================================
void run_mha_fwd(Flash_fwd_params &params, hipStream_t stream, bool force_split_kernel=false) {
#if defined(BUILD_FA_FWD)
    const char* fa_debug = std::getenv("FA_DEBUG");
    if (fa_debug != nullptr) {
        if (std::strcmp(fa_debug, "5") == 0) return;
        else if (std::strcmp(fa_debug, "C") == 0) {PRINT_PARAMS}; // for c interface debug
    }
#if defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
    const bool minimal_fwd_supported =
        params.d == 16 && params.d_value == 16
        && !params.is_e4m3 && !params.is_e5m2
        && params.attn_mask == nullptr && params.padding_mask == nullptr
        && params.seqused_k == nullptr && !force_split_kernel
        && (params.layout == 0 || params.layout == 1)
        && is_hdim16_supported_arch();
    if (!minimal_fwd_supported) {
        printf("\x1b[31mminimal hdim16 C interface only supports gfx936/gfx938 "
               "regular Q/K/V head_dim=16 fp16/bf16 forward\033[0m\n");
        assert(false && "unsupported minimal hdim16 forward configuration");
        return;
    }
    FP16_SWITCH(!params.is_bf16, [&] {
        run_mha_fwd_<elem_type, 16, 16>(params, stream);
    });
#else
    if (params.seqused_k != nullptr) {
        // Prefix prefill attention
        if (params.is_e4m3 || params.is_e5m2) {
            using elem_type = BFloat16;
            if (params.d == 128 and params.d_value == 128) {
                run_fp8_mha_fwd_prefix_prefill_<elem_type, 128, 128>(params, stream);
            } else if (params.d == 192 and params.d_value == 128) {
                run_fp8_mha_fwd_prefix_prefill_<elem_type, 192, 128>(params, stream);
            } else if (params.d == 192 and params.d_value == 192) {
                run_fp8_mha_fwd_prefix_prefill_<elem_type, 192, 192>(params, stream);
            } else if (params.d == 256 and params.d_value == 256) {
                run_fp8_mha_fwd_prefix_prefill_<elem_type, 256, 256>(params, stream);
            } else {
                assert(false && "FP8 prefix prefill only supports head_dim=128/128, 192/128, 192/192, or 256/256");
            }
        } else{
            FP16_SWITCH(!params.is_bf16, [&] {
                if (params.d == 128 and params.d_value == 128) {
                    run_mha_fwd_prefix_prefill_<elem_type, 128, 128>(params, stream);
                } else if (params.d == 192 and params.d_value == 128) {
                    run_mha_fwd_prefix_prefill_<elem_type, 192, 128>(params, stream);
                } else if (params.d == 192 and params.d_value == 192) {
                    run_mha_fwd_prefix_prefill_<elem_type, 192, 192>(params, stream);
                } else if (params.d == 256 and params.d_value == 256) {
                    run_mha_fwd_prefix_prefill_<elem_type, 256, 256>(params, stream); // used in gemma2-9b
                } 
            });
        }
    }
    else if (params.attn_mask != nullptr) {
        if (params.b == 0 || params.seqlen_q == 0) return;
        // Legacy prefix mask: FP16 D64/D128; HEADDIM_128_ONLY excludes D64.
        // Use attnmask for per-element masks.
        const bool d_supported =
#if defined(HEADDIM_128_ONLY)
            params.d == 128;
#else
            params.d == 128 || params.d == 64;
#endif
        if (!d_supported || params.is_bf16) {
#if defined(HEADDIM_128_ONLY)
            const char *supported = "fp16 head_dim == 128 (this build is HEADDIM_128_ONLY)";
#else
            const char *supported = "fp16 head_dim 64 or 128";
#endif
            printf("\x1b[31mflash_attn attn_mask entry (torch.sdpa style): only %s is "
                   "implemented, got %s with head_dim = %d. "
                   "Use the attnmask entry for a real per-element mask "
                   "(head_dim 32/64/128).\033[0m\n",
                   supported, params.is_bf16 ? "bf16" : "fp16", int(params.d));
            assert(false && "unsupported attn_mask configuration");
            std::abort();   // Reject unsupported configurations in release builds too.
        }
        FP16_SWITCH(!params.is_bf16, [&] {
            if (params.d == 128) {
                run_mha_fwd_attn_mask_<elem_type, 128, 128>(params, stream);
            }
#ifndef HEADDIM_128_ONLY
            else {
                run_mha_fwd_attn_mask_<elem_type, 64, 64>(params, stream);
            }
#endif
        });
    }
    else if (params.padding_mask != nullptr) {
        // Encoder attention, bert. etc.
        FP16_SWITCH(!params.is_bf16, [&] {
            if (params.d == 64) {
                run_mha_fwd_padding_mask_<elem_type, 64, 64>(params, stream);
            } else if (params.d == 128) {
                run_mha_fwd_padding_mask_<elem_type, 128, 128>(params, stream);
            }
        });
    }
    else {
        // Decoder-only attention
        FP16_SWITCH(!params.is_bf16, [&] {
            if (params.is_e4m3) {
                using elem_type = BFloat16;
                if (params.d == 128 and params.d_value == 128) {
                    run_fp8_mha_fwd_<elem_type, 128, 128>(params, stream);
#ifndef HEADDIM_128_ONLY
                } else if (params.d == 192 and params.d_value == 128) {
                    run_fp8_mha_fwd_<elem_type, 192, 128>(params, stream);
                } else if (params.d == 192 and params.d_value == 192) {
                    run_fp8_mha_fwd_<elem_type, 192, 192>(params, stream);
#endif
                } else if (params.d == 256 and params.d_value == 256) {
                    run_fp8_mha_fwd_<elem_type, 256, 256>(params, stream);
                } else {
                    assert(false && "FP8 forward only supports head_dim=128/128, 192/128, 192/192, or 256/256");
                }
            } else {
            #if defined(HEADDIM_128_ONLY)
                run_mha_fwd_<elem_type, 128, 128>(params, stream);
            #elif defined(HEADDIM_192_128_ONLY)
                run_mha_fwd_<elem_type, 192, 128>(params, stream);
            #else
                if (params.d == 16 && params.d_value == 16 && is_hdim16_supported_arch()) {
                    run_mha_fwd_<elem_type, 16, 16>(params, stream);
                } else if (params.d == 72 && params.d_value == 72) {
                    run_mha_fwd_<elem_type, 72, 72>(params, stream);
                } else {
                    ALL_HEADDIM_SWITCH(params.d, params.d_value, [&] {
                        run_mha_fwd_<elem_type, kHeadDimQ, kHeadDimV>(params, stream);
                    });
                }
            #endif
            }
        });
    }
#endif  // FLASH_ATTN_HDIM16_C_INTERFACE_ONLY
#else   // !BUILD_FA_FWD
    std::fprintf(stderr,
                 "[flash_hg] run_mha_fwd is not built in this core "
                 "(FLASH_ATTN_HG_CORE_MODE does not include 1)\n");
    std::abort();
#endif  // BUILD_FA_FWD
}

void (*run_mha_fwd_c)(Flash_fwd_params&, hipStream_t, bool) = run_mha_fwd;

// ====================================================================================================================================
//                                                               BWD
// ====================================================================================================================================
void run_mha_bwd(Flash_bwd_params &params, hipStream_t stream, const bool configure=false) {
#if defined(BUILD_FA_BWD)
    const char* fa_debug = std::getenv("FA_DEBUG");
    if (fa_debug != nullptr) {
        if (std::strcmp(fa_debug, "5") == 0) return;
        else { printFlashBwdParams(params); };
    }
#if defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
    if (!(params.d == 16 && params.d_value == 16 && !params.is_e4m3 && is_hdim16_supported_arch())) {
        printf("\x1b[31mminimal hdim16 C interface only supports gfx936/gfx938 "
               "Q/K/V head_dim=16 fp16/bf16 backward\033[0m\n");
        assert(false && "unsupported minimal hdim16 backward configuration");
        return;
    }
    FP16_SWITCH(!params.is_bf16, [&] {
        run_mha_bwd_<elem_type, 16, 16>(params, stream, configure);
    });
#else
    ElementType_SWITCH(params.is_bf16, params.is_e4m3, [&] {
        #if defined(HEADDIM_128_ONLY)
            run_mha_bwd_<elem_type, 128, 128>(params, stream, configure);
        #elif defined(HEADDIM_192_128_ONLY)
            run_mha_bwd_<elem_type, 192, 128>(params, stream, configure);
        #else
            if (params.d == 16 && params.d_value == 16 && is_hdim16_supported_arch()) {
                run_mha_bwd_<elem_type, 16, 16>(params, stream, configure);
            } else {
                HEADDIM_SWITCH(params.d, params.d_value, [&] {
                    run_mha_bwd_<elem_type, kHeadDimQ, kHeadDimV>(params, stream, configure);
                });
            }
        #endif
    });
#endif  // FLASH_ATTN_HDIM16_C_INTERFACE_ONLY
#else   // !BUILD_FA_BWD
    std::fprintf(stderr,
                 "[flash_hg] run_mha_bwd is not built in this core "
                 "(FLASH_ATTN_HG_CORE_MODE does not include 2)\n");
    std::abort();
#endif  // BUILD_FA_BWD
}

// ====================================================================================================================================
//                                                              PA
// ====================================================================================================================================
void run_mha_fwd_kvcache(Flash_fwd_params &params, hipStream_t stream, bool force_split_kernel=false) {
#if defined(BUILD_FA_KVCACHE)
    const char* fa_debug = std::getenv("FA_DEBUG");
    if (fa_debug != nullptr) {
        if (std::strcmp(fa_debug, "5") == 0) return;
        else if (std::strcmp(fa_debug, "C") == 0) {PRINT_PARAMS}; // for c interface debug
    }
    // head dim 闸门: 不支持的组合在此报错, 避免被派发到不匹配的模板 (含 HEADDIM_*_ONLY 构建)。
    if (not PA_HEADDIM_SUPPORTED(params.d, params.d_value)) {
        printf("\x1b[31mPagedAttention (run_mha_fwd_kvcache) only supports headdim(q/k)/headdim(v) "
               "of 128/128, 192/128, 192/192, or 256/256 (subset depending on this build), "
               "but got %d/%d!\033[0m\n", params.d, params.d_value);
        assert(false && "unsupported head dimension for PagedAttention");
        return;
    }
    if (getArch() == 930 && (params.is_e4m3 || params.is_e5m2)) {
        using elem_type = BFloat16;
        if (params.d != 128 or params.d_value != 128) {
            printf("gfx92a FP8 pa only supports headdim=128!\n");
            assert(params.d == 128 and params.d_value == 128);
        }
        run_fp8_fwd_splitkv_dispatch<elem_type, 128, 128>(params, stream);
        return;
    }
    FP16_SWITCH(!params.is_bf16, [&] {
    #ifdef HEADDIM_128_ONLY
        run_mha_fwd_splitkv_dispatch<elem_type, 128, 128>(params, stream);
    #elif defined(HEADDIM_192_128_ONLY)
        if (params.d == 192 and params.d_value == 128)
            run_mha_fwd_splitkv_dispatch<elem_type, 192, 128>(params, stream);
    #else
        PA_HEADDIM_SWITCH(params.d, params.d_value, [&] {
            run_mha_fwd_splitkv_dispatch<elem_type, kHeadDimQ, kHeadDimV>(params, stream);
        });
    #endif
    });
#else
    std::fprintf(stderr,
                 "[flash_hg] run_mha_fwd_kvcache is not built in this core "
                 "(FLASH_ATTN_HG_CORE_MODE does not include 3)\n");
    std::abort();
#endif
}

// ATTNMASK

inline void attnmask_require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[flash-attn][attnmask] %s\n", msg);
        std::abort();
    }
}

// Empty Q has no output rows. Empty K still needs the O/LSE epilogue.
inline bool attnmask_prepare(Flash_fwd_params_attnmask &params) {
    attnmask_require(params.b >= 0 && params.seqlen_q >= 0 && params.seqlen_k >= 0,
                     "attnmask requires nonnegative batch and sequence lengths");
    attnmask_require(!params.is_e4m3 && !params.is_e5m2, "attnmask only supports fp16/bf16");
    // All HIPC attn-mask kernels are instantiated without dropout and do not
    // produce a P buffer. Keep the C interface from silently changing either
    // request into a different operation.
    attnmask_require(params.p_dropout == 1.f, "attnmask does not support dropout");
    attnmask_require(params.p_ptr == nullptr, "attnmask does not support return_softmax");
    // Accept both raw causal windows and the normalized form from set_params_fprop.
    const bool causal_window = params.is_causal && params.window_size_right == 0 &&
        (params.window_size_left < 0 || params.window_size_left >= params.seqlen_k);
    attnmask_require((params.window_size_left < 0 && params.window_size_right < 0) || causal_window,
                     "attnmask does not support sliding-window local attention");
    if (params.b == 0 || params.seqlen_q == 0) return false;
    if (params.cu_seqlens_q != nullptr || params.cu_seqlens_k != nullptr) {
        params.is_seqlens_k_cumulative = true;
    }
    if (params.is_causal) {
        params.window_size_right = 0;
    }
    if (params.window_size_left >= params.seqlen_k) {
        params.window_size_left = -1;
    }
    if (params.window_size_right >= params.seqlen_k) {
        params.window_size_right = -1;
    }
    return true;
}

inline void attnmask_check_bias(const Flash_fwd_params_attnmask &params) {
    attnmask_require(params.seqlen_k == 0 || params.attn_bias_ptr != nullptr, "attnmask bias requires attn_bias_ptr");
    attnmask_require(params.d == 32, "attnmask bias only supports headdim=32");
}

inline void attnmask_check_additive(const Flash_fwd_params_attnmask &params) {
    attnmask_require(params.seqlen_k == 0 || params.additive_mask_ptr != nullptr, "attnmask additive requires additive_mask_ptr");
    attnmask_require(params.seqlen_k == 0 || params.attn_bias_ptr != nullptr, "attnmask additive requires attn_bias_ptr");
    attnmask_require(params.num_windows > 0, "attnmask additive requires num_windows > 0");
    attnmask_require(params.d == 32, "attnmask additive only supports headdim=32");
}

// Read strided additive masks and bias directly; no workspace is needed.

#if defined(BUILD_FA_FWD) && !defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
void run_mha_fwd_attnmask_strided_fp16(Flash_fwd_params_attnmask&, hipStream_t, bool);
void run_mha_fwd_attnmask_strided_bf16(Flash_fwd_params_attnmask&, hipStream_t, bool);

static bool attnmask_try_strided(Flash_fwd_params_attnmask& params,
                                 hipStream_t stream, bool use_additive) {
    // A populated additive pointer selects additive+bias mode.
    if (!use_additive && params.additive_mask_ptr != nullptr) return false;
    const int arch_id = attnmask_arch_id();
    if ((arch_id != 936 && arch_id != 938) || params.d != 32 || params.layout != 1 ||
        params.is_causal || params.p_dropout != 1.f || params.p_ptr != nullptr ||
        params.cu_seqlens_q != nullptr || params.cu_seqlens_k != nullptr ||
        params.alibi_slopes_ptr != nullptr || params.s_aux_ptr != nullptr ||
        params.softcap != 0.f || params.window_size_left >= 0 || params.window_size_right >= 0 ||
        params.seqlen_q <= 0 || params.seqlen_k <= 0 ||
        params.seqlen_q > 513 || params.seqlen_k > 513) return false;
    // Limit raw fragments to measured grids to avoid occupancy loss.
    if (params.seqlen_k < 31) return false;
    const uint64_t row_ctas = static_cast<uint64_t>(params.b) * params.h *
        ((params.seqlen_q + 63) / 64);
    if (params.seqlen_k > 64 && row_ctas > 64) {
        const bool aligned_window_path = arch_id == 936 && params.seqlen_k >= 128 &&
            (params.attn_bias_seq_q_stride & 1) != 0 &&
            (!use_additive || (params.additive_mask_seq_q_stride & 1) != 0);
        if (!aligned_window_path) return false;
    }
    // S49 additive uses its dedicated specialization.
    if (use_additive && params.seqlen_q == 49 && params.seqlen_k == 49) return false;
    const bool bias_unaligned = (params.attn_bias_seq_q_stride & 1) != 0 ||
        (params.attn_bias_head_stride & 1) != 0 ||
        (reinterpret_cast<uintptr_t>(params.attn_bias_ptr) & 3) != 0;
    const bool additive_unaligned = use_additive &&
        ((params.additive_mask_seq_q_stride & 1) != 0 ||
         (params.additive_mask_window_stride & 1) != 0 ||
         (reinterpret_cast<uintptr_t>(params.additive_mask_ptr) & 3) != 0);
    if (!bias_unaligned && !additive_unaligned) return false;
    if (params.is_bf16) run_mha_fwd_attnmask_strided_bf16(params, stream, use_additive);
    else run_mha_fwd_attnmask_strided_fp16(params, stream, use_additive);
    return true;
}
#endif

void run_mha_fwd_attnmask(Flash_fwd_params_attnmask &params, hipStream_t stream) {
#if defined(BUILD_FA_FWD) && !defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
    if (!attnmask_prepare(params)) return;
    attnmask_require(params.seqlen_k == 0 || params.mask_ptr != nullptr, "attnmask requires mask_ptr");
    attnmask_require(params.d == 32 || params.d == 64 || params.d == 128,
                     "attnmask only supports headdim=32/64/128");

    FP16_SWITCH(!params.is_bf16, [&] {
        if (params.d <= 32) {
            run_mha_fwd_attnmask_<elem_type, 32, 32>(params, stream);
        } else if (params.d <= 64) {
            run_mha_fwd_attnmask_<elem_type, 64, 64>(params, stream);
        } else {
            run_mha_fwd_attnmask_<elem_type, 128, 128>(params, stream);
        }
    });
#else
    std::fprintf(stderr, "[flash-attn][attnmask] BUILD_FA_FWD is disabled\n");
    std::abort();
#endif
}

void run_mha_fwd_attnmask_bias(Flash_fwd_params_attnmask &params, hipStream_t stream) {
#if defined(BUILD_FA_FWD) && !defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
    if (!attnmask_prepare(params)) return;
    attnmask_check_bias(params);
    if (attnmask_try_strided(params, stream, false)) return;

    FP16_SWITCH(!params.is_bf16, [&] {
        run_mha_fwd_attnmask_<elem_type, 32, 32>(params, stream);
    });
#else
    std::fprintf(stderr, "[flash-attn][attnmask] BUILD_FA_FWD is disabled\n");
    std::abort();
#endif
}

void run_mha_fwd_attnmask_bias_144(Flash_fwd_params_attnmask &params, hipStream_t stream) {
#if defined(BUILD_FA_FWD) && !defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
    attnmask_require(params.seqlen_q == 144 && params.seqlen_k == 144,
                     "attnmask bias_144 requires seqlen_q == seqlen_k == 144");
    if (!attnmask_prepare(params)) return;
    attnmask_check_bias(params);
    attnmask_require(!params.is_causal, "attnmask bias_144 only supports non-causal attention");

    FP16_SWITCH(!params.is_bf16, [&] {
        run_mha_fwd_attnmask_<elem_type, 32, 32>(params, stream);
    });
#else
    std::fprintf(stderr, "[flash-attn][attnmask] BUILD_FA_FWD is disabled\n");
    std::abort();
#endif
}

void run_mha_fwd_attnmask_additive(Flash_fwd_params_attnmask &params, hipStream_t stream) {
#if defined(BUILD_FA_FWD) && !defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
    if (!attnmask_prepare(params)) return;
    attnmask_check_additive(params);
    if (attnmask_try_strided(params, stream, true)) return;

    FP16_SWITCH(!params.is_bf16, [&] {
        run_mha_fwd_attnmask_<elem_type, 32, 32>(params, stream);
    });
#else
    std::fprintf(stderr, "[flash-attn][attnmask] BUILD_FA_FWD is disabled\n");
    std::abort();
#endif
}

void run_mha_fwd_attnmask_additive_144(Flash_fwd_params_attnmask &params, hipStream_t stream) {
#if defined(BUILD_FA_FWD) && !defined(FLASH_ATTN_HDIM16_C_INTERFACE_ONLY)
    attnmask_require(params.seqlen_q == 144 && params.seqlen_k == 144,
                     "attnmask additive_144 requires seqlen_q == seqlen_k == 144");
    if (!attnmask_prepare(params)) return;
    attnmask_check_additive(params);
    attnmask_require(!params.is_causal,
                     "attnmask additive_144 only supports non-causal attention");

    FP16_SWITCH(!params.is_bf16, [&] {
        run_mha_fwd_attnmask_<elem_type, 32, 32>(params, stream);
    });
#else
    std::fprintf(stderr, "[flash-attn][attnmask] BUILD_FA_FWD is disabled\n");
    std::abort();
#endif
}

#endif  // FLASH_C_API_EXTERN_ONLY
