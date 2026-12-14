// SPDX-License-Identifier: Apache-2.0
// Adapted from the framework's QSA/DMTP HIP kernels.
#include "qsa_kv.h"

namespace {
using namespace qsa_kv;

struct __align__(4) bf16x2 {
    uint16_t v[2];
};

struct MainKvStrides {
    int64_t k_blk;
    int64_t k_tok;
    int64_t k_head;
    int64_t v_blk;
    int64_t v_tok;
    int64_t v_head;
};

__device__ __forceinline__ float wave64_reduce_sum(float val) {
    val += __shfl_down(val, 32, 64);
    val += __shfl_down(val, 16, 64);
    val += __shfl_down(val, 8, 64);
    val += __shfl_down(val, 4, 64);
    val += __shfl_down(val, 2, 64);
    val += __shfl_down(val, 1, 64);
    return val;
}

__device__ __forceinline__ int fast_mod3_u5(int c) {
    int q = (c * 11) >> 5;
    int r = c - q * 3;
    return (r >= 3) ? (r - 3) : r;
}

template <bool COS_SIN_BF16>
__device__ __forceinline__ float load_cs_val(const void* cs_ptr, int64_t idx) {
    if constexpr (COS_SIN_BF16) {
        return bf16_bits_to_float(static_cast<const uint16_t*>(cs_ptr)[idx]);
    } else {
        return static_cast<const float*>(cs_ptr)[idx];
    }
}

__device__ __forceinline__ float load_inv_scale(const float* scale_ptr, float fallback_inv_scale) {
    return (scale_ptr != nullptr) ? (1.0f / (*scale_ptr)) : fallback_inv_scale;
}

// Wave64 helper for D=128 (2 elements/lane) GemmaRMSNorm + Partial Interleaved 3D/1D NeoX RoPE (rotary_dim=64):
//   Lanes 0..15 own dims [0..31], Lanes 16..31 own dims [32..63] -> partner is (lane ^ 16)!
template <bool IS_MROPE, bool COS_SIN_BF16>
__device__ __forceinline__ bf16x2 wave64_norm_mrope_d128(
    float v0,
    float v1,
    const uint16_t* __restrict__ norm_w,
    const void* __restrict__ cos_sin_cache,
    int64_t pos_t,
    int64_t pos_h,
    int64_t pos_w,
    int mrope_sec1,
    int mrope_sec2,
    float eps,
    int lane) {
    float sq = v0 * v0 + v1 * v1;
    sq = wave64_reduce_sum(sq);
    sq = __shfl(sq, 0, 64);
    const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const bf16x2 wp = reinterpret_cast<const bf16x2*>(norm_w)[lane];
    float y0 = v0 * rrms * (1.0f + bf16_bits_to_float(wp.v[0]));
    float y1 = v1 * rrms * (1.0f + bf16_bits_to_float(wp.v[1]));

    // Match unfused GemmaRMSNorm BF16 output before RoPE
    y0 = bf16_bits_to_float(float_to_bf16_bits_rne(y0));
    y1 = bf16_bits_to_float(float_to_bf16_bits_rne(y1));

    const float p0 = __shfl_xor(y0, 16, 64);
    const float p1 = __shfl_xor(y1, 16, 64);
    if (lane < 32) {
        const int sec1_lim = mrope_sec1 * 3;
        const int sec2_lim = mrope_sec2 * 3;
        const int c0 = (lane & 15) * 2;
        const int c1 = c0 + 1;

        int64_t pt0 = pos_t, pt1 = pos_t;
        if constexpr (IS_MROPE) {
            const int m0 = fast_mod3_u5(c0);
            if (m0 == 1 && c0 < sec1_lim) pt0 = pos_h;
            else if (m0 == 2 && c0 < sec2_lim) pt0 = pos_w;

            const int m1 = fast_mod3_u5(c1);
            if (m1 == 1 && c1 < sec1_lim) pt1 = pos_h;
            else if (m1 == 2 && c1 < sec2_lim) pt1 = pos_w;
        }
        const float cos0 = load_cs_val<COS_SIN_BF16>(cos_sin_cache, pt0 * 64 + c0);
        const float sin0 = load_cs_val<COS_SIN_BF16>(cos_sin_cache, pt0 * 64 + 32 + c0);
        const float cos1 = load_cs_val<COS_SIN_BF16>(cos_sin_cache, pt1 * 64 + c1);
        const float sin1 = load_cs_val<COS_SIN_BF16>(cos_sin_cache, pt1 * 64 + 32 + c1);

        if (lane < 16) {
            y0 = y0 * cos0 - p0 * sin0;
            y1 = y1 * cos1 - p1 * sin1;
        } else {
            y0 = y0 * cos0 + p0 * sin0;
            y1 = y1 * cos1 + p1 * sin1;
        }
    }

    bf16x2 out_p;
    out_p.v[0] = float_to_bf16_bits_rne(y0);
    out_p.v[1] = float_to_bf16_bits_rne(y1);
    return out_p;
}

// ============================================================================
// SINGLE-LAUNCH FUSED QSA PREPARE FOR BW gfx936 (FP8_E5M2 & BF16 KV CACHE):
//   Replaces ALL ~10 unfused QSA Indexer + Main Attention preparation kernels
//   when `self.use_fused_qsa_prepare` is disabled on `gfx936` FP8_E5M2!
//
//   Grid = (num_k_work + num_q_work + num_main_work,), Block = 64 (1 Wave64/CTA):
//     [0 .. num_k_work-1]:
//       Indexer K 4-to-1 group mean pooling (across chunk + circular raw state ring)
//       + GemmaRMSNorm + 3D/1D mRoPE + compressed_cache write
//       + raw state ring & RoPE position tail commit (on work_in_request == 0)
//     [num_k_work .. num_k_work + num_q_work - 1]:
//       Indexer Q GemmaRMSNorm + 3D/1D mRoPE -> q_out [T, 4, 128]
//     [num_k_work + num_q_work .. end]:
//       Main Attention Q/Gate/K/V split + Q/K GemmaRMSNorm + 3D/1D mRoPE
//       + Stride-Aware Interleaved FP8_E5M2 (or BF16 draft) KV Cache write!
// ============================================================================
template <bool MAIN_KV_FP8_E5M2, bool IS_2D_POS, bool IS_K_MROPE, bool CACHE_HAS_ROPE_POS, bool COS_SIN_BF16>
__launch_bounds__(64, 8)
__global__ void qsa_prepare_fp8_e5m2_kernel(
    // Indexer Q/K inputs
    const uint16_t* __restrict__ idx_q,
    int64_t idx_q_stride_tok,
    const uint16_t* __restrict__ idx_k,
    int64_t idx_k_stride_tok,
    const int64_t* __restrict__ positions,
    int64_t pos_stride_axis,
    int64_t pos_stride_tok,
    const void* __restrict__ cos_sin_cache,
    const uint16_t* __restrict__ idx_q_norm_w,
    const uint16_t* __restrict__ idx_k_norm_w,
    float idx_eps,
    uint16_t* __restrict__ idx_q_out,
    int64_t idx_q_out_stride_tok,
    int64_t idx_q_out_stride_head,
    // Indexer side caches
    uint16_t* __restrict__ state_cache,
    int64_t state_stride_blk,
    int64_t state_stride_tok,
    const int64_t* __restrict__ state_slots,
    const int32_t* __restrict__ state_block_table,
    int64_t state_table_stride_req,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ logical_positions,
    const int64_t* __restrict__ compressed_slots,
    const int32_t* __restrict__ k_work_metadata,
    uint16_t* __restrict__ compressed_cache,
    int64_t comp_stride_blk,
    int64_t comp_stride_tok,
    int num_tokens,
    int num_state_blocks,
    int num_comp_blocks,
    int num_k_work,
    int idx_hq,
    int compress_ratio,
    int state_size,
    int comp_page_size,
    int mrope_sec1,
    int mrope_sec2,
    // Main attention inputs/outputs
    const uint16_t* __restrict__ main_qkv,
    int64_t main_qkv_stride_tok,
    const uint16_t* __restrict__ main_q_norm_w,
    const uint16_t* __restrict__ main_k_norm_w,
    float main_eps,
    uint16_t* __restrict__ main_q_out,
    uint16_t* __restrict__ main_gate_out,
    void* __restrict__ main_k_cache,
    void* __restrict__ main_v_cache,
    MainKvStrides main_kv_strides,
    const int64_t* __restrict__ main_slot_mapping,
    const float* __restrict__ main_k_scale_ptr,
    const float* __restrict__ main_v_scale_ptr,
    float fallback_inv_k_scale,
    float fallback_inv_v_scale,
    int main_hq,
    int main_hk,
    int main_page_size, int64_t main_slots, int num_requests) {
    constexpr int D = 128;
    constexpr int MAIN_D = 256;

    const int pid = blockIdx.x;
    const int lane = threadIdx.x;  // 0..63
    const int num_q_work = num_tokens * idx_hq;
    const int num_index_work = num_k_work + num_q_work;

    // ------------------------------------------------------------------------
    // BRANCH A: Main Attention (paired Wave64: Q_h+Gate_h or K_h+V_h)
    // ------------------------------------------------------------------------
    if (pid >= num_index_work) {
        const int main_pid = pid - num_index_work;
        const int total_pairs = main_hq + main_hk;
        const int t = main_pid / total_pairs;
        const int pair_idx = main_pid % total_pairs;
        const bool is_kv = (pair_idx >= main_hq);
        const int h_local = is_kv ? (pair_idx - main_hq) : pair_idx;

        const uint16_t* row_ptr = main_qkv + static_cast<int64_t>(t) * main_qkv_stride_tok;
        const uint16_t* qk_src;
        if (!is_kv) {
            qk_src = row_ptr + static_cast<int64_t>(2 * h_local) * MAIN_D;
            const bf16x4 gpack = reinterpret_cast<const bf16x4*>(qk_src + MAIN_D)[lane];
            reinterpret_cast<bf16x4*>(main_gate_out + (static_cast<int64_t>(t) * main_hq + h_local) * MAIN_D)[lane] = gpack;
        } else {
            qk_src = row_ptr + static_cast<int64_t>(2 * main_hq + h_local) * MAIN_D;
        }

        const bf16x4 xpack = reinterpret_cast<const bf16x4*>(qk_src)[lane];
        const bf16x4 wpack = reinterpret_cast<const bf16x4*>(is_kv ? main_k_norm_w : main_q_norm_w)[lane];

        float v[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = bf16_bits_to_float(xpack.v[j]);
            sq += v[j] * v[j];
        }
        sq = wave64_reduce_sum(sq);
        sq = __shfl(sq, 0, 64);
        const float rrms = rsqrtf(sq * (1.0f / static_cast<float>(MAIN_D)) + main_eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y = v[j] * rrms * (1.0f + bf16_bits_to_float(wpack.v[j]));
            // Match unfused BF16 rounding before RoPE on dims [0..63]
            if (lane < 16) y = bf16_bits_to_float(float_to_bf16_bits_rne(y));
            v[j] = y;
        }

        const int64_t pos_t = positions[static_cast<int64_t>(t) * pos_stride_tok];
        int64_t pos_h = pos_t;
        int64_t pos_w = pos_t;
        if constexpr (IS_2D_POS) {
            pos_h = positions[pos_stride_axis + static_cast<int64_t>(t) * pos_stride_tok];
            pos_w = positions[2 * pos_stride_axis + static_cast<int64_t>(t) * pos_stride_tok];
        }

        const int sec1_lim = mrope_sec1 * 3;
        const int sec2_lim = mrope_sec2 * 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float partner = __shfl_xor(v[j], 8, 64);
            if (lane < 16) {
                const int c = (lane & 7) * 4 + j;
                int64_t p_val = pos_t;
                if constexpr (IS_2D_POS) {
                    const int m3 = fast_mod3_u5(c);
                    if (m3 == 1 && c < sec1_lim) p_val = pos_h;
                    else if (m3 == 2 && c < sec2_lim) p_val = pos_w;
                }
                const float cos_v = load_cs_val<COS_SIN_BF16>(cos_sin_cache, p_val * 64 + c);
                const float sin_v = load_cs_val<COS_SIN_BF16>(cos_sin_cache, p_val * 64 + 32 + c);
                if (lane < 8) v[j] = v[j] * cos_v - partner * sin_v;
                else          v[j] = v[j] * cos_v + partner * sin_v;
            }
        }

        if (!is_kv) {
            bf16x4 out_pack;
            #pragma unroll
            for (int j = 0; j < 4; ++j) out_pack.v[j] = float_to_bf16_bits_rne(v[j]);
            reinterpret_cast<bf16x4*>(main_q_out + (static_cast<int64_t>(t) * main_hq + h_local) * MAIN_D)[lane] = out_pack;
        } else {
            const int64_t slot = main_slot_mapping[t];
            if (slot >= 0 && slot < main_slots) {
                const uint16_t* v_src = row_ptr + static_cast<int64_t>(2 * main_hq + main_hk + h_local) * MAIN_D;
                const bf16x4 vpack = reinterpret_cast<const bf16x4*>(v_src)[lane];
                const int64_t blk = slot / main_page_size;
                const int64_t off = slot % main_page_size;
                const int64_t k_base = blk * main_kv_strides.k_blk + off * main_kv_strides.k_tok + h_local * main_kv_strides.k_head;
                const int64_t v_base = blk * main_kv_strides.v_blk + off * main_kv_strides.v_tok + h_local * main_kv_strides.v_head;
                if constexpr (MAIN_KV_FP8_E5M2) {
                    const float inv_ks = load_inv_scale(main_k_scale_ptr, fallback_inv_k_scale);
                    const float inv_vs = load_inv_scale(main_v_scale_ptr, fallback_inv_v_scale);
                    uint32_t k_packed =
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(float_to_bf16_bits_rne(v[0])) * inv_ks))) |
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(float_to_bf16_bits_rne(v[1])) * inv_ks)) << 8) |
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(float_to_bf16_bits_rne(v[2])) * inv_ks)) << 16) |
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(float_to_bf16_bits_rne(v[3])) * inv_ks)) << 24);
                    uint32_t v_packed =
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(vpack.v[0]) * inv_vs))) |
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(vpack.v[1]) * inv_vs)) << 8) |
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(vpack.v[2]) * inv_vs)) << 16) |
                        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(vpack.v[3]) * inv_vs)) << 24);
                    reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(main_k_cache) + k_base)[lane] = k_packed;
                    reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(main_v_cache) + v_base)[lane] = v_packed;
                } else {
                    bf16x4 k_bf16;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) k_bf16.v[j] = float_to_bf16_bits_rne(v[j]);
                    reinterpret_cast<bf16x4*>(reinterpret_cast<uint16_t*>(main_k_cache) + k_base)[lane] = k_bf16;
                    reinterpret_cast<bf16x4*>(reinterpret_cast<uint16_t*>(main_v_cache) + v_base)[lane] = vpack;
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // BRANCH B: Indexer Q (1 Wave64 per (token, idx_head), D=128)
    // ------------------------------------------------------------------------
    if (pid >= num_k_work) {
        const int q_pid = pid - num_k_work;
        const int t = q_pid / idx_hq;
        const int h = q_pid % idx_hq;

        const bf16x2 qp = reinterpret_cast<const bf16x2*>(
            idx_q + static_cast<int64_t>(t) * idx_q_stride_tok + h * D)[lane];
        const int64_t pos_t = positions[static_cast<int64_t>(t) * pos_stride_tok];
        int64_t pos_h = pos_t;
        int64_t pos_w = pos_t;
        if constexpr (IS_2D_POS) {
            pos_h = positions[pos_stride_axis + static_cast<int64_t>(t) * pos_stride_tok];
            pos_w = positions[2 * pos_stride_axis + static_cast<int64_t>(t) * pos_stride_tok];
        }
        const bf16x2 out_p = wave64_norm_mrope_d128<IS_2D_POS, COS_SIN_BF16>(
            bf16_bits_to_float(qp.v[0]), bf16_bits_to_float(qp.v[1]),
            idx_q_norm_w, cos_sin_cache, pos_t, pos_h, pos_w,
            mrope_sec1, mrope_sec2, idx_eps, lane);
        reinterpret_cast<bf16x2*>(
            idx_q_out + static_cast<int64_t>(t) * idx_q_out_stride_tok +
            static_cast<int64_t>(h) * idx_q_out_stride_head)[lane] = out_p;
        return;
    }

    // ------------------------------------------------------------------------
    // BRANCH C: Indexer K Compression + Circular Raw State Ring Commit
    // ------------------------------------------------------------------------
    const int request = k_work_metadata[pid * 2 + 0];
    const int work_in_req = k_work_metadata[pid * 2 + 1];
    if (request < 0 || request >= num_requests || work_in_req < 0) return;

    const int query_start = query_start_loc[request];
    const int query_end = query_start_loc[request + 1];
    const int query_len = query_end - query_start;
    if (query_start < 0 || query_end > num_tokens || query_len <= 0) return;

    const int chunk_end = logical_positions[query_end - 1];
    const int chunk_start = chunk_end - query_len + 1;
    const int num_groups = (chunk_end + 1) / compress_ratio - chunk_start / compress_ratio;

    if (work_in_req < num_groups) {
        const int first_boundary = ((chunk_start + compress_ratio) / compress_ratio) * compress_ratio - 1;
        const int end_position = first_boundary + work_in_req * compress_ratio;
        const int boundary_token = query_start + end_position - chunk_start;
        const bool valid_tok = (boundary_token >= query_start && boundary_token < query_end && boundary_token < num_tokens);
        const int64_t comp_slot = valid_tok ? compressed_slots[boundary_token] : -1;
        const bool valid = valid_tok && (comp_slot >= 0) && (comp_slot < static_cast<int64_t>(num_comp_blocks) * comp_page_size);

        if (valid) {
            const int state_block = state_block_table[static_cast<int64_t>(request) * state_table_stride_req];
            const bool state_blk_valid = (state_block >= 0 && state_block < num_state_blocks);
            const int first_position = end_position - (compress_ratio - 1);

            float sum0 = 0.0f;
            float sum1 = 0.0f;
            #pragma unroll 4
            for (int g = 0; g < compress_ratio; ++g) {
                const int src_pos = first_position + g;
                bf16x2 kp = {{0, 0}};
                if (src_pos >= chunk_start) {
                    const int src_tok = query_start + src_pos - chunk_start;
                    if (src_tok >= query_start && src_tok < query_end && src_tok < num_tokens) {
                        kp = reinterpret_cast<const bf16x2*>(idx_k + static_cast<int64_t>(src_tok) * idx_k_stride_tok)[lane];
                    }
                } else if (state_blk_valid) {
                    const uint16_t* cached_row = state_cache
                        + static_cast<int64_t>(state_block) * state_stride_blk
                        + static_cast<int64_t>(src_pos % state_size) * state_stride_tok;
                    kp = reinterpret_cast<const bf16x2*>(cached_row)[lane];
                }
                sum0 += bf16_bits_to_float(kp.v[0]);
                sum1 += bf16_bits_to_float(kp.v[1]);
            }

            // Match unfused BF16 pooled tensor before GemmaRMSNorm
            const float inv_cr = 1.0f / static_cast<float>(compress_ratio);
            const float p0 = bf16_bits_to_float(float_to_bf16_bits_rne(sum0 * inv_cr));
            const float p1 = bf16_bits_to_float(float_to_bf16_bits_rne(sum1 * inv_cr));

            int64_t pos_t = first_position;
            int64_t pos_h = first_position;
            int64_t pos_w = first_position;
            if constexpr (CACHE_HAS_ROPE_POS) {
                if (first_position >= chunk_start) {
                    const int first_tok = query_start + first_position - chunk_start;
                    if (first_tok >= query_start && first_tok < query_end && first_tok < num_tokens) {
                        pos_t = positions[static_cast<int64_t>(first_tok) * pos_stride_tok];
                        if constexpr (IS_2D_POS) {
                            pos_h = positions[pos_stride_axis + static_cast<int64_t>(first_tok) * pos_stride_tok];
                            pos_w = positions[2 * pos_stride_axis + static_cast<int64_t>(first_tok) * pos_stride_tok];
                        } else {
                            pos_h = pos_t;
                            pos_w = pos_t;
                        }
                    }
                } else if (state_blk_valid) {
                    const int64_t* tail = reinterpret_cast<const int64_t*>(
                        state_cache
                        + static_cast<int64_t>(state_block) * state_stride_blk
                        + static_cast<int64_t>(first_position % state_size) * state_stride_tok
                        + D);
                    pos_t = tail[0];
                    pos_h = tail[1];
                    pos_w = tail[2];
                }
            }

            const bf16x2 y_out = wave64_norm_mrope_d128<IS_K_MROPE, COS_SIN_BF16>(
                p0, p1, idx_k_norm_w, cos_sin_cache, pos_t, pos_h, pos_w,
                mrope_sec1, mrope_sec2, idx_eps, lane);

            const int64_t comp_blk = comp_slot / comp_page_size;
            const int64_t comp_row = comp_slot % comp_page_size;
            reinterpret_cast<bf16x2*>(
                compressed_cache + comp_blk * comp_stride_blk + comp_row * comp_stride_tok)[lane] = y_out;
        }
    }

    if (work_in_req == 0) {
        // Single Wave64 executes in lockstep; fence memory before overwriting ring suffix
        asm volatile("" ::: "memory");
        const int num_state_rows = (query_len < state_size) ? query_len : state_size;
        #pragma unroll 4
        for (int s_off = 0; s_off < num_state_rows; ++s_off) {
            const int tok = query_end - num_state_rows + s_off;
            if (tok < query_start || tok >= query_end || tok >= num_tokens) continue;
            const int64_t slot = state_slots[tok];
            if (slot < 0 || slot >= static_cast<int64_t>(num_state_blocks) * state_size) continue;

            uint16_t* state_row = state_cache
                + (slot / state_size) * state_stride_blk
                + (slot % state_size) * state_stride_tok;
            const bf16x2 kp = reinterpret_cast<const bf16x2*>(idx_k + static_cast<int64_t>(tok) * idx_k_stride_tok)[lane];
            reinterpret_cast<bf16x2*>(state_row)[lane] = kp;

            if constexpr (CACHE_HAS_ROPE_POS) {
                if (lane == 0) {
                    int64_t pt = positions[static_cast<int64_t>(tok) * pos_stride_tok];
                    int64_t ph = IS_2D_POS ? positions[pos_stride_axis + static_cast<int64_t>(tok) * pos_stride_tok] : pt;
                    int64_t pw = IS_2D_POS ? positions[2 * pos_stride_axis + static_cast<int64_t>(tok) * pos_stride_tok] : pt;
                    int64_t* tail = reinterpret_cast<int64_t*>(state_row + D);
                    tail[0] = pt;
                    tail[1] = ph;
                    tail[2] = pw;
                }
            }
        }
    }
}

}  // namespace

void qsa_prepare_fp8(
    const at::Tensor& idx_q,
    const at::Tensor& idx_k,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& idx_q_norm_w,
    const at::Tensor& idx_k_norm_w,
    double idx_eps,
    const at::Tensor& idx_q_out,
    const at::Tensor& state_cache,
    const at::Tensor& state_slots,
    const at::Tensor& state_block_table,
    const at::Tensor& query_start_loc,
    const at::Tensor& logical_positions,
    const at::Tensor& compressed_cache,
    const at::Tensor& compressed_slots,
    const at::Tensor& k_work_metadata,
    int64_t compress_ratio,
    int64_t mrope_sec1,
    int64_t mrope_sec2,
    bool is_k_mrope,
    bool cache_has_rope_pos,
    const at::Tensor& main_qkv,
    const at::Tensor& main_q_norm_w,
    const at::Tensor& main_k_norm_w,
    double main_eps,
    const at::Tensor& main_q_out,
    const at::Tensor& main_gate_out,
    const at::Tensor& main_k_cache,
    const at::Tensor& main_v_cache,
    const at::Tensor& main_slot_mapping,
    c10::optional<at::Tensor> main_k_scale_t,
    c10::optional<at::Tensor> main_v_scale_t,
    double main_k_scale,
    double main_v_scale) {
    qsa_kv::check_cache(idx_q, main_k_cache, main_v_cache, true);
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(idx_q.get_device())};
    const bool main_kv_fp8_e5m2 = qsa_kv::is_e5m2(main_k_cache);
    const int num_tokens = static_cast<int>(idx_q.size(0));
    if (num_tokens == 0) return;

    const int idx_hq = static_cast<int>(idx_q_out.size(1));
    const int num_k_work = static_cast<int>(k_work_metadata.size(0));
    const int main_hq = static_cast<int>(main_q_out.size(1));
    const int main_hk = static_cast<int>(main_k_cache.size(2));
    const int main_page_size = static_cast<int>(main_k_cache.size(1));

    const auto device = idx_q.device();
    for (const auto* t : {&idx_q, &idx_k, &idx_q_out, &state_cache, &compressed_cache, &main_qkv}) {
        TORCH_CHECK(t->device() == device && t->scalar_type() == at::kBFloat16 &&
                    t->stride(-1) == 1, "expected BF16 data with contiguous channels on the Q device");
    }
    for (const auto* t : {&idx_q_norm_w, &idx_k_norm_w, &main_q_norm_w, &main_k_norm_w,
                          &main_q_out, &main_gate_out}) {
        TORCH_CHECK(t->device() == device && t->scalar_type() == at::kBFloat16 && t->is_contiguous(),
                    "expected contiguous BF16 norm weights and main outputs on Q device");
    }
    for (const auto* t : {&query_start_loc, &logical_positions, &state_slots, &compressed_slots,
                          &main_slot_mapping, &k_work_metadata, &cos_sin_cache}) {
        TORCH_CHECK(t->device() == device && t->is_contiguous(), "expected contiguous buffers on Q device");
    }
    TORCH_CHECK(idx_q.dim() == 2 && idx_q.size(1) == idx_hq * 128 &&
                idx_k.sizes() == at::IntArrayRef({num_tokens, 128}) &&
                idx_q_out.sizes() == at::IntArrayRef({num_tokens, idx_hq, 128}) &&
                idx_q_norm_w.numel() == 128 && idx_k_norm_w.numel() == 128, "invalid indexer shape");
    TORCH_CHECK(main_qkv.sizes() == at::IntArrayRef({num_tokens, 512 * (main_hq + main_hk)}) &&
                main_q_out.sizes() == at::IntArrayRef({num_tokens, main_hq, 256}) &&
                main_gate_out.sizes() == main_q_out.sizes() && main_hq > 0 &&
                main_q_norm_w.numel() == 256 && main_k_norm_w.numel() == 256, "invalid main QKV shape");
    // Optional state suffix holds three int64 RoPE positions (12 BF16 slots).
    TORCH_CHECK(compress_ratio > 0 && state_cache.dim() >= 3 && state_cache.size(1) > 0 &&
                state_cache.size(-1) >= 128 + (cache_has_rope_pos ? 12 : 0) &&
                compressed_cache.dim() >= 3 && compressed_cache.size(1) > 0 &&
                compressed_cache.size(-1) == 128, "invalid state or compressed K cache");
    TORCH_CHECK(state_block_table.device() == device && state_block_table.dim() == 2 &&
                state_block_table.size(0) >= query_start_loc.numel() - 1 && state_block_table.size(1) &&
                k_work_metadata.dim() == 2 && k_work_metadata.size(1) == 2 &&
                logical_positions.numel() >= num_tokens && compressed_slots.numel() >= num_tokens &&
                state_slots.numel() >= num_tokens && main_slot_mapping.numel() >= num_tokens,
                "inconsistent request or token metadata");
    for (const auto* scale : {&main_k_scale_t, &main_v_scale_t}) {
        if (*scale) TORCH_CHECK((*scale)->device() == device && (*scale)->numel() == 1,
                                "KV scale must be a scalar on the Q device");
    }
    const bool is_2d_pos = (positions.dim() == 2 && positions.size(0) == 3);
    const int64_t pos_stride_axis = is_2d_pos ? positions.stride(0) : 0;
    const int64_t pos_stride_tok = is_2d_pos ? positions.stride(1) : positions.stride(0);
    const bool cs_bf16 = (cos_sin_cache.scalar_type() == at::kBFloat16);

    TORCH_CHECK(positions.device() == device && (is_2d_pos || positions.dim() == 1) &&
                positions.size(-1) >= num_tokens && cos_sin_cache.dim() == 2 &&
                cos_sin_cache.size(1) == 64 && (cs_bf16 || cos_sin_cache.scalar_type() == at::kFloat),
                "expected positions [T] or [3,T] and BF16/FP32 rotary cache [L,64]");
    const MainKvStrides kv_strides{
        main_k_cache.stride(0), main_k_cache.stride(1), main_k_cache.stride(2),
        main_v_cache.stride(0), main_v_cache.stride(1), main_v_cache.stride(2),
    };

    const float* ks_ptr = main_k_scale_t ? main_k_scale_t->data_ptr<float>() : nullptr;
    const float* vs_ptr = main_v_scale_t ? main_v_scale_t->data_ptr<float>() : nullptr;
    const float inv_ks = 1.0f / static_cast<float>(main_k_scale);
    const float inv_vs = 1.0f / static_cast<float>(main_v_scale);

    const int total_blocks = num_k_work + num_tokens * idx_hq + num_tokens * (main_hq + main_hk);
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

#define LAUNCH_QSA_PREP(FP8, P2D, KM, CPOS, CSBF)                                                \
    hipLaunchKernelGGL(                                                                          \
        (qsa_prepare_fp8_e5m2_kernel<FP8, P2D, KM, CPOS, CSBF>),                                 \
        dim3(total_blocks), dim3(64), 0, stream,                                                 \
        reinterpret_cast<const uint16_t*>(idx_q.data_ptr()), idx_q.stride(0),                    \
        reinterpret_cast<const uint16_t*>(idx_k.data_ptr()), idx_k.stride(0),                    \
        positions.data_ptr<int64_t>(), pos_stride_axis, pos_stride_tok,                          \
        cos_sin_cache.data_ptr(),                                                                \
        reinterpret_cast<const uint16_t*>(idx_q_norm_w.data_ptr()),                              \
        reinterpret_cast<const uint16_t*>(idx_k_norm_w.data_ptr()),                              \
        static_cast<float>(idx_eps),                                                             \
        reinterpret_cast<uint16_t*>(idx_q_out.data_ptr()),                                       \
        idx_q_out.stride(0), idx_q_out.stride(1),                                                \
        reinterpret_cast<uint16_t*>(state_cache.data_ptr()),                                     \
        state_cache.stride(0), state_cache.stride(1),                                            \
        state_slots.data_ptr<int64_t>(),                                                         \
        state_block_table.data_ptr<int32_t>(), state_block_table.stride(0),                      \
        query_start_loc.data_ptr<int32_t>(),                                                     \
        logical_positions.data_ptr<int32_t>(),                                                   \
        compressed_slots.data_ptr<int64_t>(),                                                    \
        k_work_metadata.data_ptr<int32_t>(),                                                     \
        reinterpret_cast<uint16_t*>(compressed_cache.data_ptr()),                                \
        compressed_cache.stride(0), compressed_cache.stride(1),                                  \
        num_tokens, static_cast<int>(state_cache.size(0)),                                       \
        static_cast<int>(compressed_cache.size(0)), num_k_work, idx_hq,                          \
        static_cast<int>(compress_ratio), static_cast<int>(state_cache.size(1)),                 \
        static_cast<int>(compressed_cache.size(1)),                                              \
        static_cast<int>(mrope_sec1), static_cast<int>(mrope_sec2),                              \
        reinterpret_cast<const uint16_t*>(main_qkv.data_ptr()), main_qkv.stride(0),              \
        reinterpret_cast<const uint16_t*>(main_q_norm_w.data_ptr()),                             \
        reinterpret_cast<const uint16_t*>(main_k_norm_w.data_ptr()),                             \
        static_cast<float>(main_eps),                                                            \
        reinterpret_cast<uint16_t*>(main_q_out.data_ptr()),                                      \
        reinterpret_cast<uint16_t*>(main_gate_out.data_ptr()),                                   \
        main_k_cache.data_ptr(), main_v_cache.data_ptr(), kv_strides,                            \
        main_slot_mapping.data_ptr<int64_t>(), ks_ptr, vs_ptr, inv_ks, inv_vs,                   \
        main_hq, main_hk, main_page_size, main_k_cache.size(0) * main_page_size,         \
        static_cast<int>(query_start_loc.numel() - 1))

#define DISPATCH_CS(FP8, P2D, KM, CPOS)                                                          \
    do {                                                                                         \
        if (cs_bf16) { LAUNCH_QSA_PREP(FP8, P2D, KM, CPOS, true); }                              \
        else         { LAUNCH_QSA_PREP(FP8, P2D, KM, CPOS, false); }                             \
    } while (0)

#define DISPATCH_CPOS(FP8, P2D, KM)                                                              \
    do {                                                                                         \
        if (cache_has_rope_pos) { DISPATCH_CS(FP8, P2D, KM, true); }                             \
        else                    { DISPATCH_CS(FP8, P2D, KM, false); }                            \
    } while (0)

#define DISPATCH_POS(FP8)                                                                        \
    do {                                                                                         \
        if (is_2d_pos) { DISPATCH_CPOS(FP8, true, true); }                                       \
        else if (is_k_mrope) { DISPATCH_CPOS(FP8, false, true); }                                \
        else { DISPATCH_CPOS(FP8, false, false); }                                               \
    } while (0)

    if (main_kv_fp8_e5m2) { DISPATCH_POS(true); }
    else                  { DISPATCH_POS(false); }

#undef DISPATCH_POS
#undef DISPATCH_CPOS
#undef DISPATCH_CS
#undef LAUNCH_QSA_PREP
    C10_HIP_CHECK(hipGetLastError());
}
