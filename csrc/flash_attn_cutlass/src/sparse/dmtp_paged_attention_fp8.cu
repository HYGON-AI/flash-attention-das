// SPDX-License-Identifier: Apache-2.0
// Adapted from the framework's QSA/DMTP HIP kernels.
#include "qsa_kv.h"

namespace {
using namespace qsa_kv;

using fp16_t = _Float16;
using half4_t = _Float16 __attribute__((ext_vector_type(4)));
using float4_t = float __attribute__((ext_vector_type(4)));
static constexpr float kLog2e = 1.4426950408889634074f;
static constexpr int kHeadDim = 256;

// Exact fp8_e5m2x4 (uint32) -> fp16x4 (half4_t) via 2x v_perm_b32:
// fp8_e5m2 (1s+5e+2m, bias=15) << 8 == fp16 (1s+5e+10m, bias=15) bit-exact.
__device__ __forceinline__ half4_t unpack_fp8_e5m2x4_to_half4(uint32_t packed) {
    uint32_t h01 = __builtin_amdgcn_perm(0u, packed, 0x01040004u);
    uint32_t h23 = __builtin_amdgcn_perm(0u, packed, 0x03040204u);
    union {
        uint32_t u[2];
        half4_t h;
    } cvt;
    cvt.u[0] = h01;
    cvt.u[1] = h23;
    return cvt.h;
}

// Transpose four E5M2 bytes across the wave's four 16-lane groups.
// First pair adjacent groups, then exchange the low/high 32-lane halves.
__device__ __forceinline__ uint32_t transpose_v_bytes(uint32_t x, int group) {
    const uint32_t peer = __shfl_xor(x, 16, 64);
    const uint32_t pair = __builtin_amdgcn_perm(peer, x,
        (group & 1) ? 0x03070105u : 0x06020400u);
    return __builtin_amdgcn_perm(__shfl_xor(pair, 32, 64), pair,
        (group & 2) ? 0x03020706u : 0x05040100u);
}

// Slow-path byte offset for tokens crossing block boundary or partial tail
__device__ __forceinline__ int64_t compute_kv_off_slow(
    int pos, int split_end, int tile_delta,
    int cur_blk_idx, int cur_blk_off, int block_size,
    const int32_t* __restrict__ req_bt, int num_pages,
    int64_t blk_stride, int64_t tok_stride
) {
    if (pos >= split_end) return -1;
    int b_off = cur_blk_off + tile_delta;
    int b_idx = cur_blk_idx;
    while (b_off >= block_size) {
        b_off -= block_size;
        b_idx += 1;
    }
    const int64_t phys_blk = static_cast<int64_t>(req_bt[b_idx]);
    if (phys_blk < 0 || phys_blk >= num_pages) return -1;
    return phys_blk * blk_stride + static_cast<int64_t>(b_off) * tok_stride;
}

// ============================================================================
// Stage 1A (up to 32 query rows): D-Split 4-Wave (MW=2) / 2-Wave (MW=1) Kernel
// ============================================================================
template <int MW, bool SPLIT_KV>
__launch_bounds__(MW * 2 * 64, 2)
__global__ void dmtp_paged_attn_fp8_e5m2_dsplit_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_cache_ptr,
    const uint8_t* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    uint16_t* __restrict__ out_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_lse_ptr,
    int group_size, float v_scale, int num_pages,
    int q_len,
    int max_num_blocks, int64_t table_stride,
    int block_size,
    int window_size,
    float scale_log2e,
    int num_splits,
    int64_t q_req_stride,
    int64_t q_tok_stride,
    int64_t q_head_stride,
    int64_t o_req_stride,
    int64_t o_tok_stride,
    int64_t o_head_stride,
    int64_t k_blk_stride,
    int64_t k_tok_stride,
    int64_t k_head_stride,
    int64_t v_blk_stride,
    int64_t v_tok_stride,
    int64_t v_head_stride
) {
    constexpr int TOTAL_WAVES = MW * 2;
    constexpr int G_STEPS = 4 / TOTAL_WAVES; // 2 for MW=1, 1 for MW=2

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int req_id = blockIdx.z;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int wave_m = wave_id >> 1;
    const int wave_d = wave_id & 1;
    const int d_blk_base = wave_d * 8;
    const int d_elem_base = wave_d * 128;

    const int lane = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int m_total = q_len * group_size;
    const int m_idx = wave_m * 16 + lane_row;
    const bool m_valid = (m_idx < m_total);

    const int seq_len = min(int64_t(seq_lens_ptr[req_id]), int64_t(max_num_blocks) * block_size);
    int kv_start = (window_size > 0) ? (seq_len - window_size) : 0;
    if (kv_start < 0) kv_start = 0;
    const int kv_end = seq_len;

    int split_start = kv_start;
    int split_end = kv_end;
    if constexpr (SPLIT_KV) {
        const int total_kv = kv_end - kv_start;
        if (total_kv <= 0) {
            split_start = 0;
            split_end = 0;
        } else {
            const int per_split = (((total_kv + num_splits - 1) / num_splits) + 15) & ~15;
            split_start = kv_start + split_id * per_split;
            split_end = split_start + per_split;
            if (split_end > kv_end) split_end = kv_end;
        }
        if (split_start >= split_end) {
            if (m_valid && wave_d == 0 && lane_grp == 0) {
                const int64_t lse_base =
                    (((static_cast<int64_t>(req_id) * gridDim.y + kv_head) * num_splits + split_id) * m_total);
                partial_lse_ptr[lse_base + m_idx] = -INFINITY;
            }
            return;
        }
    } else {
        if (kv_start >= kv_end) {
            if (m_valid) {
                const int q_pos = m_idx / group_size;
                const int q_head = kv_head * group_size + (m_idx % group_size);
                uint16_t* o_row = out_ptr + req_id * o_req_stride + q_pos * o_tok_stride + q_head * o_head_stride;
                bf16x4 z = {{0, 0, 0, 0}};
                #pragma unroll
                for (int d_blk = 0; d_blk < 8; ++d_blk) {
                    *reinterpret_cast<bf16x4*>(o_row + d_elem_base + d_blk * 16 + lane_grp * 4) = z;
                }
            }
            return;
        }
    }

    half4_t q_reg[8];
    if (m_valid) {
        const int q_pos = m_idx / group_size;
        const int q_head = kv_head * group_size + (m_idx % group_size);
        const uint16_t* q_row = q_ptr + req_id * q_req_stride + q_pos * q_tok_stride + q_head * q_head_stride;
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            bf16x4 raw = *reinterpret_cast<const bf16x4*>(q_row + d_elem_base + d_blk * 16 + lane_grp * 4);
            half4_t h;
            h[0] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[0]));
            h[1] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[1]));
            h[2] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[2]));
            h[3] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[3]));
            q_reg[d_blk] = h;
        }
    } else {
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            q_reg[d_blk] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    float4_t o_acc[8];
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) {
        o_acc[d_blk] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    // Keep K stores 16-byte aligned. Pad the next row by one vector.
    __shared__ uint4 lds_k[16][17];
    // XOR the column with its 16-byte row for both LDS stores and MMAC reads.
    __shared__ uint32_t lds_v[4][272];
    __shared__ float4_t lds_s[MW][2][64];

    const int32_t* req_bt = block_table_ptr + static_cast<int64_t>(req_id) * table_stride;
    const uint8_t* k_head_base = k_cache_ptr + static_cast<int64_t>(kv_head) * k_head_stride + lane_row * 16;
    const uint8_t* v_head_base = v_cache_ptr + static_cast<int64_t>(kv_head) * v_head_stride + lane_row * 16;

    const uint4 zero_u4 = {0u, 0u, 0u, 0u};

    uint4 k_buf[G_STEPS];
    uint4 v_buf[G_STEPS];

    int cur_blk_idx = split_start / block_size;
    int cur_blk_off = split_start - cur_blk_idx * block_size;

    auto issue_tile_loads = [&](int tile_pos, int b_idx, int b_off) {
        // Fast path: entire 16-token tile resides inside a single physical block
        if (b_off + 16 <= block_size && tile_pos + 16 <= split_end) {
            const int64_t phys_blk = static_cast<int64_t>(req_bt[b_idx]);
            if (phys_blk < 0 || phys_blk >= num_pages) {
                #pragma unroll
                for (int i = 0; i < G_STEPS; ++i) k_buf[i] = v_buf[i] = zero_u4;
                return;
            }
            const uint8_t* kb = k_head_base + phys_blk * k_blk_stride + static_cast<int64_t>(b_off) * k_tok_stride;
            const uint8_t* vb = v_head_base + phys_blk * v_blk_stride + static_cast<int64_t>(b_off) * v_tok_stride;
            #pragma unroll
            for (int g_step = 0; g_step < G_STEPS; ++g_step) {
                const int k_grp = g_step * TOTAL_WAVES + wave_id;
                const int k_tok = k_grp * 4 + lane_grp;
                const int v_tok = lane_grp * 4 + k_grp;
                k_buf[g_step] = *reinterpret_cast<const uint4*>(kb + static_cast<int64_t>(k_tok) * k_tok_stride);
                v_buf[g_step] = *reinterpret_cast<const uint4*>(vb + static_cast<int64_t>(v_tok) * v_tok_stride);
            }
        } else {
            #pragma unroll
            for (int g_step = 0; g_step < G_STEPS; ++g_step) {
                const int k_grp = g_step * TOTAL_WAVES + wave_id;
                const int k_tok = k_grp * 4 + lane_grp;
                const int v_tok = lane_grp * 4 + k_grp;
                const int64_t koff = compute_kv_off_slow(
                    tile_pos + k_tok, split_end, k_tok, b_idx, b_off, block_size, req_bt, num_pages, k_blk_stride, k_tok_stride);
                const int64_t voff = compute_kv_off_slow(
                    tile_pos + v_tok, split_end, v_tok, b_idx, b_off, block_size, req_bt, num_pages, v_blk_stride, v_tok_stride);
                k_buf[g_step] = (koff >= 0) ? *reinterpret_cast<const uint4*>(k_head_base + koff) : zero_u4;
                v_buf[g_step] = (voff >= 0) ? *reinterpret_cast<const uint4*>(v_head_base + voff) : zero_u4;
            }
        }
    };

    auto commit_tile_to_lds = [&]() {
        #pragma unroll
        for (int g_step = 0; g_step < G_STEPS; ++g_step) {
            const int k_grp = g_step * TOTAL_WAVES + wave_id;
            const int k_tok = k_grp * 4 + lane_grp;
            lds_k[k_tok][lane_row] = k_buf[g_step];

            const uint32_t v_arr[4] = {
                v_buf[g_step].x, v_buf[g_step].y, v_buf[g_step].z, v_buf[g_step].w
            };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t x = v_arr[c];
                lds_v[k_grp][lane_row * 16 + ((c * 4 + lane_grp) ^ lane_row)] =
                    transpose_v_bytes(x, lane_grp);
            }
        }
    };

    issue_tile_loads(split_start, cur_blk_idx, cur_blk_off);
    commit_tile_to_lds();
    __syncthreads();

    for (int tile_start = split_start; tile_start < split_end; tile_start += 16) {
        const int next_tile = tile_start + 16;
        cur_blk_off += 16;
        while (cur_blk_off >= block_size) {
            cur_blk_off -= block_size;
            cur_blk_idx += 1;
        }
        if (next_tile < split_end) {
            issue_tile_loads(next_tile, cur_blk_idx, cur_blk_off);
        }

        float4_t s_part = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            uint32_t k_packed = reinterpret_cast<const uint32_t*>(&lds_k[lane_row][d_blk_base + d_blk])[lane_grp];
            half4_t k_h4 = unpack_fp8_e5m2x4_to_half4(k_packed);
            s_part = __builtin_amdgcn_mmac_f32_16x16x16f16(q_reg[d_blk], k_h4, s_part);
        }
        lds_s[wave_m][wave_d][lane] = s_part;
        __syncthreads();

        float4_t other = lds_s[wave_m][wave_d ^ 1][lane];
        float s0 = (tile_start + 0 + lane_grp < split_end) ? ((s_part[0] + other[0]) * scale_log2e) : -INFINITY;
        float s1 = (tile_start + 4 + lane_grp < split_end) ? ((s_part[1] + other[1]) * scale_log2e) : -INFINITY;
        float s2 = (tile_start + 8 + lane_grp < split_end) ? ((s_part[2] + other[2]) * scale_log2e) : -INFINITY;
        float s3 = (tile_start + 12 + lane_grp < split_end) ? ((s_part[3] + other[3]) * scale_log2e) : -INFINITY;

        float tile_max = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 64));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 32, 64));

        float new_max = fmaxf(row_max, tile_max);
        float rescale = (row_max == -INFINITY) ? 0.0f : exp2f(row_max - new_max);

        float p0 = (s0 == -INFINITY) ? 0.0f : exp2f(s0 - new_max);
        float p1 = (s1 == -INFINITY) ? 0.0f : exp2f(s1 - new_max);
        float p2 = (s2 == -INFINITY) ? 0.0f : exp2f(s2 - new_max);
        float p3 = (s3 == -INFINITY) ? 0.0f : exp2f(s3 - new_max);

        float tile_sum = (p0 + p1) + (p2 + p3);

        row_sum = row_sum * rescale + tile_sum;
        row_max = new_max;

        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            o_acc[d_blk][0] *= rescale;
            o_acc[d_blk][1] *= rescale;
            o_acc[d_blk][2] *= rescale;
            o_acc[d_blk][3] *= rescale;
        }

        half4_t p_h4 = {
            static_cast<fp16_t>(p0),
            static_cast<fp16_t>(p1),
            static_cast<fp16_t>(p2),
            static_cast<fp16_t>(p3)
        };

        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            uint32_t v_packed = lds_v[lane_grp][d_elem_base + d_blk * 16 + (lane_row ^ (d_blk_base + d_blk))];
            half4_t v_h4 = unpack_fp8_e5m2x4_to_half4(v_packed);
            o_acc[d_blk] = __builtin_amdgcn_mmac_f32_16x16x16f16(p_h4, v_h4, o_acc[d_blk]);
        }

        if (next_tile < split_end) {
            __syncthreads();
            commit_tile_to_lds();
            __syncthreads();
        }
    }

    // All four lanes share the same running maximum and rescale factor.
    // Combine their partial normalizers just once at the end of the split.
    row_sum += __shfl_xor(row_sum, 16, 64);
    row_sum += __shfl_xor(row_sum, 32, 64);
    if (m_valid) {
        const float inv_l = (row_sum > 0.0f) ? (v_scale / row_sum) : 0.0f;
        if constexpr (SPLIT_KV) {
            const int64_t lse_base =
                (((static_cast<int64_t>(req_id) * gridDim.y + kv_head) * num_splits + split_id) * m_total);
            if (wave_d == 0 && lane_grp == 0) {
                partial_lse_ptr[lse_base + m_idx] = (row_sum > 0.0f) ? (row_max + log2f(row_sum)) : -INFINITY;
            }
            float* po_row = partial_o_ptr + (lse_base + m_idx) * kHeadDim + d_elem_base;
            #pragma unroll
            for (int d_blk = 0; d_blk < 8; ++d_blk) {
                po_row[d_blk * 16 + 0 + lane_grp]  = o_acc[d_blk][0] * inv_l;
                po_row[d_blk * 16 + 4 + lane_grp]  = o_acc[d_blk][1] * inv_l;
                po_row[d_blk * 16 + 8 + lane_grp]  = o_acc[d_blk][2] * inv_l;
                po_row[d_blk * 16 + 12 + lane_grp] = o_acc[d_blk][3] * inv_l;
            }
        } else {
            const int q_pos = m_idx / group_size;
            const int q_head = kv_head * group_size + (m_idx % group_size);
            uint16_t* o_row = out_ptr + req_id * o_req_stride + q_pos * o_tok_stride + q_head * o_head_stride + d_elem_base;
            #pragma unroll
            for (int d_blk = 0; d_blk < 8; ++d_blk) {
                o_row[d_blk * 16 + 0 + lane_grp]  = float_to_bf16_bits_rne(o_acc[d_blk][0] * inv_l);
                o_row[d_blk * 16 + 4 + lane_grp]  = float_to_bf16_bits_rne(o_acc[d_blk][1] * inv_l);
                o_row[d_blk * 16 + 8 + lane_grp]  = float_to_bf16_bits_rne(o_acc[d_blk][2] * inv_l);
                o_row[d_blk * 16 + 12 + lane_grp] = float_to_bf16_bits_rne(o_acc[d_blk][3] * inv_l);
            }
        }
    }
}

// ============================================================================
// Stage 1B (tiles of up to 64 query rows): Full-D 4-Wave (256-thread) Kernel
// ============================================================================
template <bool SPLIT_KV>
__launch_bounds__(256, 1)
__global__ void dmtp_paged_attn_fp8_e5m2_full4w_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_cache_ptr,
    const uint8_t* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    uint16_t* __restrict__ out_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_lse_ptr,
    int group_size, float v_scale, int num_pages,
    int q_len,
    int max_num_blocks, int64_t table_stride,
    int block_size,
    int window_size,
    float scale_log2e,
    int num_splits,
    int64_t q_req_stride,
    int64_t q_tok_stride,
    int64_t q_head_stride,
    int64_t o_req_stride,
    int64_t o_tok_stride,
    int64_t o_head_stride,
    int64_t k_blk_stride,
    int64_t k_tok_stride,
    int64_t k_head_stride,
    int64_t v_blk_stride,
    int64_t v_tok_stride,
    int64_t v_head_stride
) {
    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    // Each group of 64 query rows shares its KV head and request.
    const int tiles = (q_len * group_size + 63) / 64;
    const int req_id = blockIdx.z / tiles;
    const int tile_row = (blockIdx.z % tiles) * 64;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;      // 0..3
    const int lane = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int m_total = q_len * group_size;
    const int m_idx = tile_row + wave_id * 16 + lane_row;
    const bool m_valid = (m_idx < m_total);

    const int seq_len = min(int64_t(seq_lens_ptr[req_id]), int64_t(max_num_blocks) * block_size);
    int kv_start = (window_size > 0) ? (seq_len - window_size) : 0;
    if (kv_start < 0) kv_start = 0;
    const int kv_end = seq_len;

    int split_start = kv_start;
    int split_end = kv_end;
    if constexpr (SPLIT_KV) {
        const int total_kv = kv_end - kv_start;
        if (total_kv <= 0) {
            split_start = 0;
            split_end = 0;
        } else {
            const int per_split = (((total_kv + num_splits - 1) / num_splits) + 15) & ~15;
            split_start = kv_start + split_id * per_split;
            split_end = split_start + per_split;
            if (split_end > kv_end) split_end = kv_end;
        }
        if (split_start >= split_end) {
            if (m_valid && lane_grp == 0) {
                const int64_t lse_base =
                    (((static_cast<int64_t>(req_id) * gridDim.y + kv_head) * num_splits + split_id) * m_total);
                partial_lse_ptr[lse_base + m_idx] = -INFINITY;
            }
            return;
        }
    } else {
        if (kv_start >= kv_end) {
            if (m_valid) {
                const int q_pos = m_idx / group_size;
                const int q_head = kv_head * group_size + (m_idx % group_size);
                uint16_t* o_row = out_ptr + req_id * o_req_stride + q_pos * o_tok_stride + q_head * o_head_stride;
                bf16x4 z = {{0, 0, 0, 0}};
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; ++d_blk) {
                    *reinterpret_cast<bf16x4*>(o_row + d_blk * 16 + lane_grp * 4) = z;
                }
            }
            return;
        }
    }

    half4_t q_reg[16];
    if (m_valid) {
        const int q_pos = m_idx / group_size;
        const int q_head = kv_head * group_size + (m_idx % group_size);
        const uint16_t* q_row = q_ptr + req_id * q_req_stride + q_pos * q_tok_stride + q_head * q_head_stride;
        #pragma unroll
        for (int d_blk = 0; d_blk < 16; ++d_blk) {
            bf16x4 raw = *reinterpret_cast<const bf16x4*>(q_row + d_blk * 16 + lane_grp * 4);
            half4_t h;
            h[0] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[0]));
            h[1] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[1]));
            h[2] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[2]));
            h[3] = static_cast<fp16_t>(bf16_bits_to_float(raw.v[3]));
            q_reg[d_blk] = h;
        }
    } else {
        #pragma unroll
        for (int d_blk = 0; d_blk < 16; ++d_blk) {
            q_reg[d_blk] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    float4_t o_acc[16];
    #pragma unroll
    for (int d_blk = 0; d_blk < 16; ++d_blk) {
        o_acc[d_blk] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    // Keep K stores 16-byte aligned. Pad the next row by one vector.
    __shared__ uint4 lds_k[16][17];
    // XOR the column with its 16-byte row for both LDS stores and MMAC reads.
    __shared__ uint32_t lds_v[4][272];

    const int32_t* req_bt = block_table_ptr + static_cast<int64_t>(req_id) * table_stride;
    const uint8_t* k_head_base = k_cache_ptr + static_cast<int64_t>(kv_head) * k_head_stride + lane_row * 16;
    const uint8_t* v_head_base = v_cache_ptr + static_cast<int64_t>(kv_head) * v_head_stride + lane_row * 16;

    const uint4 zero_u4 = {0u, 0u, 0u, 0u};

    const int k_tok = wave_id * 4 + lane_grp;
    const int v_tok = lane_grp * 4 + wave_id;
    uint4 k_buf, v_buf;

    int cur_blk_idx = split_start / block_size;
    int cur_blk_off = split_start - cur_blk_idx * block_size;

    auto issue_tile_loads = [&](int tile_pos, int b_idx, int b_off) {
        if (b_off + 16 <= block_size && tile_pos + 16 <= split_end) {
            const int64_t phys_blk = static_cast<int64_t>(req_bt[b_idx]);
            if (phys_blk < 0 || phys_blk >= num_pages) {
                k_buf = v_buf = zero_u4;
                return;
            }
            const uint8_t* kb = k_head_base + phys_blk * k_blk_stride + static_cast<int64_t>(b_off) * k_tok_stride;
            const uint8_t* vb = v_head_base + phys_blk * v_blk_stride + static_cast<int64_t>(b_off) * v_tok_stride;
            k_buf = *reinterpret_cast<const uint4*>(kb + static_cast<int64_t>(k_tok) * k_tok_stride);
            v_buf = *reinterpret_cast<const uint4*>(vb + static_cast<int64_t>(v_tok) * v_tok_stride);
        } else {
            const int64_t koff = compute_kv_off_slow(
                tile_pos + k_tok, split_end, k_tok, b_idx, b_off, block_size, req_bt, num_pages, k_blk_stride, k_tok_stride);
            const int64_t voff = compute_kv_off_slow(
                tile_pos + v_tok, split_end, v_tok, b_idx, b_off, block_size, req_bt, num_pages, v_blk_stride, v_tok_stride);
            k_buf = (koff >= 0) ? *reinterpret_cast<const uint4*>(k_head_base + koff) : zero_u4;
            v_buf = (voff >= 0) ? *reinterpret_cast<const uint4*>(v_head_base + voff) : zero_u4;
        }
    };

    auto commit_tile_to_lds = [&]() {
        lds_k[k_tok][lane_row] = k_buf;

        const uint32_t v_arr[4] = {v_buf.x, v_buf.y, v_buf.z, v_buf.w};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t x = v_arr[c];
            lds_v[wave_id][lane_row * 16 + ((c * 4 + lane_grp) ^ lane_row)] =
                transpose_v_bytes(x, lane_grp);
        }
    };

    issue_tile_loads(split_start, cur_blk_idx, cur_blk_off);
    commit_tile_to_lds();
    __syncthreads();

    for (int tile_start = split_start; tile_start < split_end; tile_start += 16) {
        const int next_tile = tile_start + 16;
        cur_blk_off += 16;
        while (cur_blk_off >= block_size) {
            cur_blk_off -= block_size;
            cur_blk_idx += 1;
        }
        if (next_tile < split_end) {
            issue_tile_loads(next_tile, cur_blk_idx, cur_blk_off);
        }

        float4_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d_blk = 0; d_blk < 16; ++d_blk) {
            uint32_t k_packed = reinterpret_cast<const uint32_t*>(&lds_k[lane_row][d_blk])[lane_grp];
            half4_t k_h4 = unpack_fp8_e5m2x4_to_half4(k_packed);
            s_acc = __builtin_amdgcn_mmac_f32_16x16x16f16(q_reg[d_blk], k_h4, s_acc);
        }

        float s0 = (tile_start + 0 + lane_grp < split_end) ? (s_acc[0] * scale_log2e) : -INFINITY;
        float s1 = (tile_start + 4 + lane_grp < split_end) ? (s_acc[1] * scale_log2e) : -INFINITY;
        float s2 = (tile_start + 8 + lane_grp < split_end) ? (s_acc[2] * scale_log2e) : -INFINITY;
        float s3 = (tile_start + 12 + lane_grp < split_end) ? (s_acc[3] * scale_log2e) : -INFINITY;

        float tile_max = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 64));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 32, 64));

        float new_max = fmaxf(row_max, tile_max);
        float rescale = (row_max == -INFINITY) ? 0.0f : exp2f(row_max - new_max);

        float p0 = (s0 == -INFINITY) ? 0.0f : exp2f(s0 - new_max);
        float p1 = (s1 == -INFINITY) ? 0.0f : exp2f(s1 - new_max);
        float p2 = (s2 == -INFINITY) ? 0.0f : exp2f(s2 - new_max);
        float p3 = (s3 == -INFINITY) ? 0.0f : exp2f(s3 - new_max);

        float tile_sum = (p0 + p1) + (p2 + p3);

        row_sum = row_sum * rescale + tile_sum;
        row_max = new_max;

        #pragma unroll
        for (int d_blk = 0; d_blk < 16; ++d_blk) {
            o_acc[d_blk][0] *= rescale;
            o_acc[d_blk][1] *= rescale;
            o_acc[d_blk][2] *= rescale;
            o_acc[d_blk][3] *= rescale;
        }

        half4_t p_h4 = {
            static_cast<fp16_t>(p0),
            static_cast<fp16_t>(p1),
            static_cast<fp16_t>(p2),
            static_cast<fp16_t>(p3)
        };

        #pragma unroll
        for (int d_blk = 0; d_blk < 16; ++d_blk) {
            uint32_t v_packed = lds_v[lane_grp][d_blk * 16 + (lane_row ^ d_blk)];
            half4_t v_h4 = unpack_fp8_e5m2x4_to_half4(v_packed);
            o_acc[d_blk] = __builtin_amdgcn_mmac_f32_16x16x16f16(p_h4, v_h4, o_acc[d_blk]);
        }

        if (next_tile < split_end) {
            __syncthreads();
            commit_tile_to_lds();
            __syncthreads();
        }
    }

    // All four lanes share the same running maximum and rescale factor.
    // Combine their partial normalizers just once at the end of the split.
    row_sum += __shfl_xor(row_sum, 16, 64);
    row_sum += __shfl_xor(row_sum, 32, 64);
    if (m_valid) {
        const float inv_l = (row_sum > 0.0f) ? (v_scale / row_sum) : 0.0f;
        if constexpr (SPLIT_KV) {
            const int64_t lse_base =
                (((static_cast<int64_t>(req_id) * gridDim.y + kv_head) * num_splits + split_id) * m_total);
            if (lane_grp == 0) {
                partial_lse_ptr[lse_base + m_idx] = (row_sum > 0.0f) ? (row_max + log2f(row_sum)) : -INFINITY;
            }
            float* po_row = partial_o_ptr + (lse_base + m_idx) * kHeadDim;
            #pragma unroll
            for (int d_blk = 0; d_blk < 16; ++d_blk) {
                po_row[d_blk * 16 + 0 + lane_grp]  = o_acc[d_blk][0] * inv_l;
                po_row[d_blk * 16 + 4 + lane_grp]  = o_acc[d_blk][1] * inv_l;
                po_row[d_blk * 16 + 8 + lane_grp]  = o_acc[d_blk][2] * inv_l;
                po_row[d_blk * 16 + 12 + lane_grp] = o_acc[d_blk][3] * inv_l;
            }
        } else {
            const int q_pos = m_idx / group_size;
            const int q_head = kv_head * group_size + (m_idx % group_size);
            uint16_t* o_row = out_ptr + req_id * o_req_stride + q_pos * o_tok_stride + q_head * o_head_stride;
            #pragma unroll
            for (int d_blk = 0; d_blk < 16; ++d_blk) {
                o_row[d_blk * 16 + 0 + lane_grp]  = float_to_bf16_bits_rne(o_acc[d_blk][0] * inv_l);
                o_row[d_blk * 16 + 4 + lane_grp]  = float_to_bf16_bits_rne(o_acc[d_blk][1] * inv_l);
                o_row[d_blk * 16 + 8 + lane_grp]  = float_to_bf16_bits_rne(o_acc[d_blk][2] * inv_l);
                o_row[d_blk * 16 + 12 + lane_grp] = float_to_bf16_bits_rne(o_acc[d_blk][3] * inv_l);
            }
        }
    }
}

// ============================================================================
// Stage 2: Split-KV Log-Sum-Exp Reduce Kernel
// ============================================================================
__launch_bounds__(64, 8)
__global__ void dmtp_paged_attn_fp8_e5m2_stage2_kernel(
    const float* __restrict__ partial_o_ptr,
    const float* __restrict__ partial_lse_ptr,
    uint16_t* __restrict__ out_ptr,
    int m_total, int group_size,
    int num_splits,
    int64_t o_req_stride,
    int64_t o_tok_stride,
    int64_t o_head_stride
) {
    const int m_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int req_id = blockIdx.z;
    const int lane = threadIdx.x;

    const int64_t rk_base = (static_cast<int64_t>(req_id) * gridDim.y + kv_head) * num_splits;

    float max_lse = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        float lse = partial_lse_ptr[(rk_base + s) * m_total + m_idx];
        max_lse = fmaxf(max_lse, lse);
    }

    const int q_pos = m_idx / group_size;
    const int q_head = kv_head * group_size + (m_idx % group_size);
    uint16_t* o_row = out_ptr + req_id * o_req_stride + q_pos * o_tok_stride + q_head * o_head_stride;

    if (max_lse == -INFINITY) {
        bf16x4 z = {{0, 0, 0, 0}};
        *reinterpret_cast<bf16x4*>(o_row + lane * 4) = z;
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float sum_w = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const int64_t idx = (rk_base + s) * m_total + m_idx;
        const float lse = partial_lse_ptr[idx];
        if (lse > -INFINITY) {
            const float w = exp2f(lse - max_lse);
            sum_w += w;
            const float4 po = *reinterpret_cast<const float4*>(partial_o_ptr + idx * kHeadDim + lane * 4);
            acc0 += w * po.x;
            acc1 += w * po.y;
            acc2 += w * po.z;
            acc3 += w * po.w;
        }
    }

    const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    bf16x4 out4;
    out4.v[0] = float_to_bf16_bits_rne(acc0 * inv_w);
    out4.v[1] = float_to_bf16_bits_rne(acc1 * inv_w);
    out4.v[2] = float_to_bf16_bits_rne(acc2 * inv_w);
    out4.v[3] = float_to_bf16_bits_rne(acc3 * inv_w);
    *reinterpret_cast<bf16x4*>(o_row + lane * 4) = out4;
}

// ============================================================================
// Companion KV Write Kernel: store_kv_fp8_e5m2
// ============================================================================
template <typename SlotT>
__launch_bounds__(64, 8)
__global__ void store_kv_fp8_e5m2_kernel(
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    uint8_t* __restrict__ k_cache_ptr,
    uint8_t* __restrict__ v_cache_ptr,
    const SlotT* __restrict__ slot_mapping_ptr,
    int block_size, int64_t capacity,
    float k_inv_scale,
    float v_inv_scale,
    int64_t k_in_tok_stride,
    int64_t k_in_head_stride,
    int64_t v_in_tok_stride,
    int64_t v_in_head_stride,
    int64_t k_blk_stride,
    int64_t k_tok_stride,
    int64_t k_head_stride,
    int64_t v_blk_stride,
    int64_t v_tok_stride,
    int64_t v_head_stride
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;

    const int64_t slot = static_cast<int64_t>(slot_mapping_ptr[t]);
    if (slot < 0 || slot >= capacity) return;

    const int64_t blk_idx = slot / block_size;
    const int64_t blk_off = slot - blk_idx * block_size;

    const bf16x4 k4 = *reinterpret_cast<const bf16x4*>(
        k_ptr + static_cast<int64_t>(t) * k_in_tok_stride + static_cast<int64_t>(h) * k_in_head_stride + lane * 4);
    const bf16x4 v4 = *reinterpret_cast<const bf16x4*>(
        v_ptr + static_cast<int64_t>(t) * v_in_tok_stride + static_cast<int64_t>(h) * v_in_head_stride + lane * 4);

    uint32_t kp =
        static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(k4.v[0]) * k_inv_scale)) |
        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(k4.v[1]) * k_inv_scale)) << 8) |
        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(k4.v[2]) * k_inv_scale)) << 16) |
        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(k4.v[3]) * k_inv_scale)) << 24);

    uint32_t vp =
        static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(v4.v[0]) * v_inv_scale)) |
        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(v4.v[1]) * v_inv_scale)) << 8) |
        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(v4.v[2]) * v_inv_scale)) << 16) |
        (static_cast<uint32_t>(float_to_fp8_e5m2_rne(bf16_bits_to_float(v4.v[3]) * v_inv_scale)) << 24);

    uint8_t* k_dst = k_cache_ptr + blk_idx * k_blk_stride + blk_off * k_tok_stride + static_cast<int64_t>(h) * k_head_stride;
    uint8_t* v_dst = v_cache_ptr + blk_idx * v_blk_stride + blk_off * v_tok_stride + static_cast<int64_t>(h) * v_head_stride;

    *reinterpret_cast<uint32_t*>(k_dst + lane * 4) = kp;
    *reinterpret_cast<uint32_t*>(v_dst + lane * 4) = vp;
}

}  // namespace

void dmtp_paged_attention_fp8(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& block_table, const at::Tensor& seq_lens, const at::Tensor& out,
    c10::optional<at::Tensor> partial_o_opt, c10::optional<at::Tensor> partial_lse_opt,
    int64_t q_len, int64_t window_size, double softmax_scale, int64_t num_splits,
    double k_scale, double v_scale) {
    qsa_kv::check_cache(q, k_cache, v_cache);
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    const int64_t num_reqs = seq_lens.numel();
    const int64_t kv_heads = k_cache.size(2);
    const int64_t block_size = k_cache.size(1);
    TORCH_CHECK((q.dim() == 3 || q.dim() == 4) && q.size(-1) == kHeadDim &&
                q.size(-2) > 0 && q.size(-2) % kv_heads == 0 && q_len > 0 &&
                (q.dim() == 4 ? q.size(0) == num_reqs && q.size(1) == q_len :
                                q.size(0) == num_reqs * q_len),
                "expected [batch, q_len, Hq, 256] or [batch*q_len, Hq, 256] with Hq divisible by Hkv");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && out.scalar_type() == q.scalar_type() &&
                out.device() == q.device() && out.sizes() == q.sizes() &&
                q.stride(-1) == 1 && out.stride(-1) == 1, "expected matching BF16 Q and output");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= num_reqs &&
                block_table.device() == q.device() && seq_lens.device() == q.device() &&
                block_table.stride(1) == 1 && seq_lens.is_contiguous() && num_splits > 0,
                "invalid block table, sequence lengths or split count");
    if (!num_reqs) return;
    const int group_size = q.size(-2) / kv_heads;
    const int m_total = q_len * group_size;
    const int64_t q_tok_stride = q.stride(-3), q_head_stride = q.stride(-2);
    const int64_t o_tok_stride = out.stride(-3), o_head_stride = out.stride(-2);
    const int64_t q_req_stride = q.dim() == 4 ? q.stride(0) : q_tok_stride * q_len;
    const int64_t o_req_stride = out.dim() == 4 ? out.stride(0) : o_tok_stride * q_len;
    const float scale_log2e = static_cast<float>(softmax_scale * k_scale) * kLog2e;
    const int splits = num_splits;
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

    const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
    const uint8_t* v_ptr = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
    const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
    const int32_t* sl_ptr = seq_lens.data_ptr<int32_t>();
    uint16_t* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    float* po_ptr = nullptr;
    float* plse_ptr = nullptr;
    if (splits > 1) {
        TORCH_CHECK(partial_o_opt.has_value() && partial_lse_opt.has_value(),
                    "partial_o and partial_lse must be provided when num_splits > 1");
        const auto& po = partial_o_opt.value();
        const auto& plse = partial_lse_opt.value();
        TORCH_CHECK(po.scalar_type() == at::kFloat && po.is_contiguous(), "partial_o must be contiguous fp32");
        TORCH_CHECK(plse.scalar_type() == at::kFloat && plse.is_contiguous(), "partial_lse must be contiguous fp32");
        TORCH_CHECK(po.device() == q.device() && plse.device() == q.device(), "workspace device mismatch");
        const int64_t need_lse = num_reqs * kv_heads * splits * m_total;
        TORCH_CHECK(plse.numel() >= need_lse, "partial_lse workspace too small");
        TORCH_CHECK(po.numel() >= need_lse * kHeadDim, "partial_o workspace too small");
        po_ptr = po.data_ptr<float>();
        plse_ptr = plse.data_ptr<float>();
    }

    dim3 grid(splits, kv_heads, num_reqs * ((m_total + 63) / 64));
    auto launch_all = [&](auto split_tag) {
        constexpr bool SPLIT_KV = decltype(split_tag)::value;
        auto launch = [&](auto kernel, int threads) {
            hipLaunchKernelGGL(
                kernel, grid, dim3(threads), 0, stream,
                q_ptr, k_ptr, v_ptr, bt_ptr, sl_ptr, o_ptr, po_ptr, plse_ptr,
                group_size, float(v_scale), int(k_cache.size(0)), int(q_len),
                int(block_table.size(1)), block_table.stride(0),
                int(block_size), int(window_size), scale_log2e, splits,
                q_req_stride, q_tok_stride, q_head_stride,
                o_req_stride, o_tok_stride, o_head_stride,
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2));
        };
        if (m_total <= 16) {
            launch(dmtp_paged_attn_fp8_e5m2_dsplit_kernel<1, SPLIT_KV>, 128);
        } else if (m_total <= 32) {
            launch(dmtp_paged_attn_fp8_e5m2_dsplit_kernel<2, SPLIT_KV>, 256);
        } else {
            launch(dmtp_paged_attn_fp8_e5m2_full4w_kernel<SPLIT_KV>, 256);
        }
        C10_HIP_CHECK(hipGetLastError());
        if constexpr (SPLIT_KV) {
            hipLaunchKernelGGL(dmtp_paged_attn_fp8_e5m2_stage2_kernel,
                dim3(m_total, kv_heads, num_reqs), dim3(64), 0, stream,
                po_ptr, plse_ptr, o_ptr, m_total, group_size, splits,
                o_req_stride, o_tok_stride, o_head_stride);
            C10_HIP_CHECK(hipGetLastError());
        }
    };
    if (splits == 1) launch_all(std::false_type{});
    else launch_all(std::true_type{});
}

void store_kv_fp8(
    const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& slot_mapping, double k_scale, double v_scale) {
    qsa_kv::check_cache(k, k_cache, v_cache);
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(k.get_device())};
    TORCH_CHECK(k.dim() == 3 && k.sizes() == v.sizes() && k.size(2) == kHeadDim &&
                k.size(1) == k_cache.size(2) && k.stride(2) == 1 && v.stride(2) == 1 &&
                k.device() == v.device() && k.scalar_type() == at::kBFloat16 &&
                v.scalar_type() == at::kBFloat16, "expected BF16 K/V [tokens, Hkv, 256]");
    TORCH_CHECK(slot_mapping.device() == k.device() && slot_mapping.is_contiguous() &&
                slot_mapping.numel() <= k.size(0), "invalid slot_mapping");
    if (!slot_mapping.numel()) return;
    const int page_size = k_cache.size(1);
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    auto launch = [&](auto tag) {
        using Slot = decltype(tag);
        hipLaunchKernelGGL((store_kv_fp8_e5m2_kernel<Slot>),
            dim3(k.size(1), slot_mapping.numel()), dim3(64), 0, stream,
            static_cast<const uint16_t*>(k.data_ptr()), static_cast<const uint16_t*>(v.data_ptr()),
            static_cast<uint8_t*>(k_cache.data_ptr()), static_cast<uint8_t*>(v_cache.data_ptr()),
            slot_mapping.data_ptr<Slot>(), page_size, k_cache.size(0) * page_size,
            float(1.0 / k_scale), float(1.0 / v_scale),
            k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2));
        C10_HIP_CHECK(hipGetLastError());
    };
    if (slot_mapping.scalar_type() == at::kInt) launch(int32_t{});
    else launch(int64_t{});
}
