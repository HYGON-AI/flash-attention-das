// SPDX-License-Identifier: Apache-2.0
// Adapted from the framework's QSA/DMTP HIP kernels.
#include "qsa_kv.h"
#include "static_switch.h"

namespace {
using namespace qsa_kv;

struct RopePos {
    int64_t t, h, w;
};

template<bool MultiAxis>
__device__ __forceinline__ RopePos load_position(
    const int64_t* positions, int tok, int64_t stride, int64_t axis) {
    const auto* p = positions + int64_t(tok) * stride;
    if constexpr (MultiAxis) return {p[0], p[axis], p[2 * axis]};
    return {p[0], p[0], p[0]};
}

struct HistoryRow {
    uint16_t key[128];
    RopePos pos;
    int64_t tag;  // logical position + 1, zero for uninitialized rows
};

struct RopeCheck {
    int64_t rows;
    int32_t* valid;
    HistoryRow* copy;  // first row reserved for one warning per failure type

    __device__ __forceinline__ bool require(bool ok) const {
        if (__builtin_expect(!ok, 0) && threadIdx.x == 0) {
            if (valid) {
                atomicExch(valid, 0);
            } else {
                // HIP's full assertion formatter raises register pressure even
                // on valid inputs. Keep its fail-fast behavior without formatting.
                printf("QSA Prepare: invalid RoPE position or missing history\n");
                __builtin_trap();
            }
        }
        return ok;
    }

    template<bool MultiAxis>
    __device__ __forceinline__ bool in_range(RopePos p, int sec1, int sec2) const {
        const uint64_t n = rows;  // an unsigned comparison also rejects negative indices
        return uint64_t(p.t) < n && (!MultiAxis ||
               ((!sec1 || uint64_t(p.h) < n) && (!sec2 || uint64_t(p.w) < n)));
    }

    enum Failure { Estimated = 1, Missing = 2 };

    __device__ __forceinline__ void report(Failure kind, int request, int block, int first) const {
        if (threadIdx.x != 0) return;
        if (valid) atomicExch(valid, 0);
        else if (!copy || !atomicCAS(reinterpret_cast<int*>(copy) + kind, 0, 1))
            printf("QSA Prepare: invalid history, request=%d block=%d first=%d action=%d "
                   "(1=estimated, 2=invalid placeholder); verify or retry request\n",
                   request, block, first, int(kind));
    }
};

// Only the first group crossing a chunk boundary can require history.
// A 1-D decode does not imply a text-only prefix.
template<bool MultiAxis, bool ScalarInput>
__device__ __forceinline__ bool recover_history(
    const RopeCheck& rope, RopePos& pos, const uint16_t* ring, int64_t stride,
    int request, int block, int size, int first, int start, int ratio,
    const int64_t* positions, int64_t step, const int32_t* logical, bool finite,
    int sec1, int sec2, int lane) {
    const auto* saved = rope.copy ? rope.copy + 1 + int64_t(block) * size : nullptr;
    if (saved && saved[first % size].tag) {
        bool match = size >= ratio;
        for (int i = first; match && i < start; ++i) {
            const auto& prev = saved[i % size];
            const auto* row = ring + int64_t(i % size) * stride;
            match = prev.tag == int64_t(i) + 1 &&
                    __all(reinterpret_cast<const uint32_t*>(row)[lane] ==
                          reinterpret_cast<const uint32_t*>(prev.key)[lane]);
        }
        if (match) {
            pos = saved[first % size].pos;
            if (rope.in_range<MultiAxis>(pos, sec1, sec2)) return true;
        }
    } else if constexpr (ScalarInput) {
        // No local history after P/D handoff. A linear continuation is only
        // an estimate, so signal failure even if all remaining rows agree.
        const uint64_t n = rope.rows;
        bool linear = first + 1 < start && size >= ratio && first + ratio <= rope.rows &&
                      uint64_t(pos.t) >= n && uint64_t(pos.h) >= n && uint64_t(pos.w) >= n && __all(finite);
        for (int i = first + 1; linear && i < start; ++i) {
            RopePos next;
            __builtin_memcpy(&next, ring + int64_t(i % size) * stride + 128, sizeof(next));
            linear = next.t == i && next.h == i && next.w == i;
        }
        for (int i = start; linear && i < first + ratio; ++i)
            linear = logical[i - start] == i && positions[int64_t(i - start) * step] == i;
        if (linear) {
            rope.report(RopeCheck::Estimated, request, block, first);
            pos = {first, first, first};
            return true;
        }
    }
    rope.report(RopeCheck::Missing, request, block, first);
    return false;
}

struct MainParams {
    const uint16_t *qkv, *q_norm, *k_norm;
    int64_t qkv_stride;
    float eps;
    uint16_t *q_out, *gate_out;
    void *k_cache, *v_cache;
    MainKvStrides strides;
    const int64_t* slots;
    const float *k_scale, *v_scale;
    float inv_k, inv_v;
    int hq, hk, page_size;
    int64_t capacity;
};

struct __align__(4) bf16x2 {
    uint16_t v[2];
};

__device__ __forceinline__ float wave64_reduce_sum(float val) {
    // Same reduction tree as the previous down-shuffle, without a final broadcast.
    #pragma unroll
    for (int mask = 32; mask; mask >>= 1) val += __shfl_xor(val, mask, 64);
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

// One wave per job. Grid ranges cover compressed K, indexer Q and main Q/KV.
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
    // Keep state and indexer pointers restrict-qualified. Only the main branch
    // reads this group, including the independent K and V strides.
    MainParams main, int num_requests, RopeCheck rope) {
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
        const int total_pairs = main.hq + main.hk;
        const int t = main_pid / total_pairs;
        const auto pos = load_position<IS_2D_POS>(positions, t, pos_stride_tok, pos_stride_axis);
        const int pair_idx = main_pid % total_pairs;
        const bool is_kv = (pair_idx >= main.hq);
        const int h_local = is_kv ? (pair_idx - main.hq) : pair_idx;

        const uint16_t* row_ptr = main.qkv + static_cast<int64_t>(t) * main.qkv_stride;
        const uint16_t* qk_src;
        if (!is_kv) {
            qk_src = row_ptr + static_cast<int64_t>(2 * h_local) * MAIN_D;
            const bf16x4 gpack = reinterpret_cast<const bf16x4*>(qk_src + MAIN_D)[lane];
            reinterpret_cast<bf16x4*>(main.gate_out + (static_cast<int64_t>(t) * main.hq + h_local) * MAIN_D)[lane] = gpack;
        } else {
            qk_src = row_ptr + static_cast<int64_t>(2 * main.hq + h_local) * MAIN_D;
        }

        const bf16x4 xpack = reinterpret_cast<const bf16x4*>(qk_src)[lane];
        const bf16x4 wpack = reinterpret_cast<const bf16x4*>(is_kv ? main.k_norm : main.q_norm)[lane];

        float v[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = bf16_bits_to_float(xpack.v[j]);
            sq += v[j] * v[j];
        }
        sq = wave64_reduce_sum(sq);
        const float rrms = rsqrtf(sq * (1.0f / static_cast<float>(MAIN_D)) + main.eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y = v[j] * rrms * (1.0f + bf16_bits_to_float(wpack.v[j]));
            // Match unfused BF16 rounding before RoPE on dims [0..63]
            if (lane < 16) y = bf16_bits_to_float(float_to_bf16_bits_rne(y));
            v[j] = y;
        }

        if (!rope.require(rope.in_range<IS_2D_POS>(pos, mrope_sec1, mrope_sec2))) return;
        const int sec1_lim = mrope_sec1 * 3;
        const int sec2_lim = mrope_sec2 * 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float partner = __shfl_xor(v[j], 8, 64);
            if (lane < 16) {
                const int c = (lane & 7) * 4 + j;
                int64_t p_val = pos.t;
                if constexpr (IS_2D_POS) {
                    const int m3 = fast_mod3_u5(c);
                    if (m3 == 1 && c < sec1_lim) p_val = pos.h;
                    else if (m3 == 2 && c < sec2_lim) p_val = pos.w;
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
            reinterpret_cast<bf16x4*>(main.q_out + (static_cast<int64_t>(t) * main.hq + h_local) * MAIN_D)[lane] = out_pack;
        } else {
            const int64_t slot = main.slots[t];
            if (slot >= 0 && slot < main.capacity) {
                const uint16_t* v_src = row_ptr + static_cast<int64_t>(2 * main.hq + main.hk + h_local) * MAIN_D;
                const bf16x4 vpack = reinterpret_cast<const bf16x4*>(v_src)[lane];
                int64_t k_base, v_base;
                main.strides.offsets(slot, main.page_size, h_local, k_base, v_base);
                // K must round to BF16 before FP8 quantization, just like standalone store.
                bf16x4 k_bf16;
                #pragma unroll
                for (int j = 0; j < 4; ++j) k_bf16.v[j] = float_to_bf16_bits_rne(v[j]);
                if constexpr (MAIN_KV_FP8_E5M2) {
                    const float inv_ks = main.k_scale ? inv_scale(*main.k_scale) : main.inv_k;
                    const float inv_vs = main.v_scale ? inv_scale(*main.v_scale) : main.inv_v;
                    auto* kp = static_cast<uint8_t*>(main.k_cache) + k_base;
                    auto* vp = static_cast<uint8_t*>(main.v_cache) + v_base;
                    reinterpret_cast<uint32_t*>(kp)[lane] = pack_e5m2x4(k_bf16, inv_ks);
                    reinterpret_cast<uint32_t*>(vp)[lane] = pack_e5m2x4(vpack, inv_vs);
                } else {
                    reinterpret_cast<bf16x4*>(reinterpret_cast<uint16_t*>(main.k_cache) + k_base)[lane] = k_bf16;
                    reinterpret_cast<bf16x4*>(reinterpret_cast<uint16_t*>(main.v_cache) + v_base)[lane] = vpack;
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
        const auto pos = load_position<IS_2D_POS>(positions, t, pos_stride_tok, pos_stride_axis);
        const int h = q_pid % idx_hq;

        const bf16x2 qp = reinterpret_cast<const bf16x2*>(
            idx_q + static_cast<int64_t>(t) * idx_q_stride_tok + h * D)[lane];
        if (!rope.require(rope.in_range<IS_2D_POS>(pos, mrope_sec1, mrope_sec2))) return;
        const bf16x2 out_p = wave64_norm_mrope_d128<IS_2D_POS, COS_SIN_BF16>(
            bf16_bits_to_float(qp.v[0]), bf16_bits_to_float(qp.v[1]),
            idx_q_norm_w, cos_sin_cache, pos.t, pos.h, pos.w,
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
    if (query_start < 0 || query_end > num_tokens || query_end <= query_start) return;
    const int query_len = query_end - query_start;

    const int chunk_end = logical_positions[query_end - 1];
    if (!rope.require(chunk_end >= query_len - 1 && chunk_end <= INT_MAX - compress_ratio)) return;
    const int chunk_start = chunk_end - query_len + 1;
    const int first_group = chunk_start / compress_ratio;
    const int num_groups = (chunk_end + 1) / compress_ratio - first_group;

    if (work_in_req < num_groups) {
        // Each complete group ends in this query; the first can start in the ring.
        const int first_position = (first_group + work_in_req) * compress_ratio;
        const int boundary_token = query_start + ((first_position + compress_ratio - 1) - chunk_start);
        const int64_t comp_slot = compressed_slots[boundary_token];

        // An unresolvable group must not prevent the independent ring commit
        // below. The first compression wave also owns that commit.
        const auto compress_group = [&]() {
            if (comp_slot < 0 || comp_slot >= int64_t(num_comp_blocks) * comp_page_size) return;
            const int state_block = state_block_table[static_cast<int64_t>(request) * state_table_stride_req];
            const bool state_blk_valid = (state_block >= 0 && state_block < num_state_blocks);
            // Block 0 is valid for direct FA callers. Reject missing history
            // only when this group actually needs a row from the ring.
            const int64_t comp_blk = comp_slot / comp_page_size;
            const int64_t comp_row = comp_slot % comp_page_size;
            auto* dst = reinterpret_cast<bf16x2*>(
                compressed_cache + comp_blk * comp_stride_blk + comp_row * comp_stride_tok);
            if (first_position < chunk_start &&
                (!state_blk_valid || chunk_start - first_position > state_size)) {
                rope.report(RopeCheck::Missing, request, state_block, first_position);
                dst[lane] = {{0, 0}};
                return;
            }

            float sum0 = 0.0f;
            float sum1 = 0.0f;
            #pragma unroll 4
            for (int g = 0; g < compress_ratio; ++g) {
                const int src_pos = first_position + g;
                bf16x2 kp = {{0, 0}};
                if (src_pos >= chunk_start) {
                    const int src_tok = query_start + (src_pos - chunk_start);
                    kp = reinterpret_cast<const bf16x2*>(idx_k + int64_t(src_tok) * idx_k_stride_tok)[lane];
                } else {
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

            RopePos pos{first_position, first_position, first_position};
            if (CACHE_HAS_ROPE_POS && first_position < chunk_start) {
                const auto* ring = state_cache + int64_t(state_block) * state_stride_blk;
                const auto* row = ring + int64_t(first_position % state_size) * state_stride_tok;
                __builtin_memcpy(&pos, row + D, sizeof(pos));
                if (__builtin_expect(!rope.in_range<IS_K_MROPE>(pos, mrope_sec1, mrope_sec2), 0) &&
                    !recover_history<IS_K_MROPE, !IS_2D_POS>(
                        rope, pos, ring, state_stride_tok, request, state_block, state_size,
                        first_position, chunk_start, compress_ratio, positions + int64_t(query_start) * pos_stride_tok,
                        pos_stride_tok, logical_positions + query_start, isfinite(sum0) && isfinite(sum1),
                        mrope_sec1, mrope_sec2, lane)) {
                    dst[lane] = {{0, 0}};
                    return;
                }
            } else {
                if constexpr (CACHE_HAS_ROPE_POS)
                    pos = load_position<IS_2D_POS>(positions, query_start + (first_position - chunk_start),
                                                   pos_stride_tok, pos_stride_axis);
                if (!rope.require(rope.in_range<IS_K_MROPE>(pos, mrope_sec1, mrope_sec2))) return;
            }

            const bf16x2 y_out = wave64_norm_mrope_d128<IS_K_MROPE, COS_SIN_BF16>(
                p0, p1, idx_k_norm_w, cos_sin_cache, pos.t, pos.h, pos.w,
                mrope_sec1, mrope_sec2, idx_eps, lane);

            dst[lane] = y_out;
        };
        compress_group();
    }

    if (work_in_req == 0) {
        // Finish reads in the first wave before overwriting the ring.
        asm volatile("" ::: "memory");
        const int num_state_rows = (query_len < state_size) ? query_len : state_size;
        #pragma unroll 2
        for (int s_off = 0; s_off < num_state_rows; ++s_off) {
            const int tok = query_end - num_state_rows + s_off;
            const int64_t slot = state_slots[tok];
            const bf16x2 kp = reinterpret_cast<const bf16x2*>(idx_k + int64_t(tok) * idx_k_stride_tok)[lane];
            RopePos pos{};
            int64_t tag = 0;
            if constexpr (CACHE_HAS_ROPE_POS) {
                pos = load_position<IS_2D_POS>(positions, tok, pos_stride_tok, pos_stride_axis);
                tag = int64_t(logical_positions[tok]) + 1;
            }
            if (uint64_t(slot) >= uint64_t(num_state_blocks) * state_size) continue;
            if constexpr (CACHE_HAS_ROPE_POS)
                if (!rope.require(rope.in_range<IS_2D_POS>(pos, mrope_sec1, mrope_sec2))) continue;
            uint16_t* state_row = state_cache
                + (uint64_t(slot) / unsigned(state_size)) * state_stride_blk
                + (uint64_t(slot) % unsigned(state_size)) * state_stride_tok;
            reinterpret_cast<bf16x2*>(state_row)[lane] = kp;

            if constexpr (CACHE_HAS_ROPE_POS) {
                if (lane == 0) __builtin_memcpy(state_row + D, &pos, sizeof(pos));
                if (rope.copy) {
                    auto& saved = rope.copy[slot + 1];
                    reinterpret_cast<bf16x2*>(saved.key)[lane] = kp;
                    if (lane == 0) {
                        saved.pos = pos;
                        saved.tag = tag;
                    }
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
    double main_v_scale,
    c10::optional<at::Tensor> rope_valid,
    c10::optional<at::Tensor> rope_copy) {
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
    TORCH_CHECK(compress_ratio > 0 && compress_ratio <= INT_MAX &&
                state_cache.dim() >= 3 && state_cache.size(1) > 0 &&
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
                cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == 64 &&
                (cs_bf16 || cos_sin_cache.scalar_type() == at::kFloat),
                "expected positions [T] or [3,T] and BF16/FP32 rotary cache [L,64]");
    TORCH_CHECK(mrope_sec1 >= 0 && mrope_sec1 <= 32 && mrope_sec2 >= 0 && mrope_sec2 <= 32,
                "invalid RoPE sections");
    if (rope_valid) {
        TORCH_CHECK(rope_valid->device() == device && rope_valid->scalar_type() == at::kInt &&
                    rope_valid->numel() == 1, "rope_valid must be a single int32 on the Q device");
    }
    if (rope_copy) {
        TORCH_CHECK(rope_copy->device() == device && rope_copy->scalar_type() == at::kBFloat16 &&
                    rope_copy->is_contiguous() && rope_copy->sizes() == at::IntArrayRef({
                        state_cache.size(0) * state_cache.size(1) + 1, int64_t(sizeof(HistoryRow) / sizeof(uint16_t))}),
                    "invalid QSA history copy");
    }
    const RopeCheck rope{cos_sin_cache.size(0), rope_valid ? rope_valid->data_ptr<int32_t>() : nullptr,
                         rope_copy ? static_cast<HistoryRow*>(rope_copy->data_ptr()) : nullptr};

    const auto* ks = main_k_scale_t ? main_k_scale_t->data_ptr<float>() : nullptr;
    const auto* vs = main_v_scale_t ? main_v_scale_t->data_ptr<float>() : nullptr;
    auto bf16 = [](const at::Tensor& t) { return static_cast<uint16_t*>(t.data_ptr()); };
    const MainParams main{
        bf16(main_qkv), bf16(main_q_norm_w), bf16(main_k_norm_w), main_qkv.stride(0), float(main_eps),
        bf16(main_q_out), bf16(main_gate_out), main_k_cache.data_ptr(), main_v_cache.data_ptr(),
        qsa_kv::main_kv_strides(main_k_cache, main_v_cache), main_slot_mapping.data_ptr<int64_t>(),
        ks, vs, qsa_kv::inv_scale(float(main_k_scale)), qsa_kv::inv_scale(float(main_v_scale)),
        main_hq, main_hk, main_page_size, main_k_cache.size(0) * main_page_size
    };
    const int blocks = num_k_work + num_tokens * (idx_hq + main_hq + main_hk);
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    auto launch = [&](auto kernel) {
        hipLaunchKernelGGL(kernel, dim3(blocks), dim3(64), 0, stream,
            bf16(idx_q), idx_q.stride(0), bf16(idx_k), idx_k.stride(0),
            positions.data_ptr<int64_t>(), pos_stride_axis, pos_stride_tok, cos_sin_cache.data_ptr(),
            bf16(idx_q_norm_w), bf16(idx_k_norm_w), float(idx_eps),
            bf16(idx_q_out), idx_q_out.stride(0), idx_q_out.stride(1),
            bf16(state_cache), state_cache.stride(0), state_cache.stride(1),
            state_slots.data_ptr<int64_t>(), state_block_table.data_ptr<int32_t>(), state_block_table.stride(0),
            query_start_loc.data_ptr<int32_t>(), logical_positions.data_ptr<int32_t>(),
            compressed_slots.data_ptr<int64_t>(), k_work_metadata.data_ptr<int32_t>(),
            bf16(compressed_cache), compressed_cache.stride(0), compressed_cache.stride(1),
            num_tokens, int(state_cache.size(0)), int(compressed_cache.size(0)), num_k_work, idx_hq,
            int(compress_ratio), int(state_cache.size(1)), int(compressed_cache.size(1)),
            int(mrope_sec1), int(mrope_sec2), main,
            int(query_start_loc.numel() - 1), rope);
    };
    BOOL_SWITCH(main_kv_fp8_e5m2, FP8, [&] {
        BOOL_SWITCH(cache_has_rope_pos, CachePos, [&] {
            BOOL_SWITCH(cs_bf16, CS, [&] {
                if (is_2d_pos) launch(qsa_prepare_fp8_e5m2_kernel<FP8, true, true, CachePos, CS>);
                // With 1-D positions only a cached state can supply different axes.
                else if (CachePos && is_k_mrope) launch(qsa_prepare_fp8_e5m2_kernel<FP8, false, true, true, CS>);
                else launch(qsa_prepare_fp8_e5m2_kernel<FP8, false, false, CachePos, CS>);
            });
        });
    });
    C10_HIP_CHECK(hipGetLastError());
}
