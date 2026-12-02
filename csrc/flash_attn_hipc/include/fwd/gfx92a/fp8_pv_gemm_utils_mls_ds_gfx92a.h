// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once // prepare for prefetch V in qk gemm
#include "intrinsic_mls_ds.h"
template<bool Is_even_MN, int kBlockN, int kHeadDim, int WARP_N, typename Element>
__forceinline__ __device__ void fp8_prefetch_v_to_lds(
    Element* v_ptr,
    int8_t* v_lds,
    int warp_id,
    int v_row_stride,
    int max_seq_kv_offset
) {
    // 准备 MLS 寄存器, 填充 stride
    vec4_uint v_root = prepare_for_matrix_load<kHeadDim, Element>(v_ptr);
    vec4_uint v_srsrc;
    v_srsrc[0] = v_root[0];
    v_srsrc[1] = v_root[1];
    v_srsrc[2] = v_row_stride; // stride
    v_srsrc[3] = 0x00000;

    // 4 个 wave 直接全量预取
    int v_lds_write_bytes = warp_id * WARP_N * kHeadDim * sizeof(Element);
    // 每次读取 32x128 的数据

#if defined(__gfx92a__)
    constexpr int WARP_NUM = 4;
    const int v_lds_mls_offset = warp_id * 1024;

    if constexpr (Is_even_MN) {
        v_srsrc[3] = 0;
        auto v_address = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(v_ptr + int64_t(warp_id) * 16 * v_row_stride));
        v_srsrc[0] = static_cast<uint32_t>(v_address);
        v_srsrc[1] = static_cast<uint32_t>(v_address >> 32);
        __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds+v_lds_mls_offset, 0, true, false, false, false, false);

        v_address = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(v_ptr + int64_t(warp_id + WARP_NUM) * 16 * v_row_stride));
        v_srsrc[0] = static_cast<uint32_t>(v_address);
        v_srsrc[1] = static_cast<uint32_t>(v_address >> 32);
        __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds+v_lds_mls_offset+8192, 0, true, false, false, false, false);
    } else {
        const bool has_tail = max_seq_kv_offset % 128 != 0;
        const int first_group_filter = inline_min_max<0, 16>(16 - max_seq_kv_offset);

        int v_row = warp_id * 16;
        int nm_filter = inline_min_max<0, 16>(v_row + 16 - max_seq_kv_offset);
        int v_load_row = has_tail && nm_filter == 16 ? 0 : v_row;
        if (has_tail && nm_filter == 16) nm_filter = min(first_group_filter, 15);
        auto v_address = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(v_ptr + int64_t(v_load_row) * v_row_stride));
        v_srsrc[0] = static_cast<uint32_t>(v_address);
        v_srsrc[1] = static_cast<uint32_t>(v_address >> 32);
        v_srsrc[3] = has_tail ? nm_filter << 8 : 0;
        __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds+v_lds_mls_offset, 0, true, false, false, false, false);

        v_row = (warp_id + WARP_NUM) * 16;
        nm_filter = inline_min_max<0, 16>(v_row + 16 - max_seq_kv_offset);
        v_load_row = has_tail && nm_filter == 16 ? 0 : v_row;
        if (has_tail && nm_filter == 16) nm_filter = min(first_group_filter, 15);
        v_address = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(v_ptr + int64_t(v_load_row) * v_row_stride));
        v_srsrc[0] = static_cast<uint32_t>(v_address);
        v_srsrc[1] = static_cast<uint32_t>(v_address >> 32);
        v_srsrc[3] = has_tail ? nm_filter << 8 : 0;
        __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds+v_lds_mls_offset+8192, 0, true, false, false, false, false);
    }
#else
    // tile1: 行 [warp_id*32, warp_id*32+16)
    // nm_filter=16 时整个 tile 超出边界：改为加载 warp0 的合法地址，nm_filter 对齐 warp0
    // PV MMAC 中 p_reg 对应列为 0，0 * 合法值 = 0，结果正确且不含 NaN
    int nm_filter_warp0_tile1 = inline_min_max<0, 16>(16 - max_seq_kv_offset);
    int nm_filter = inline_min_max<0, 16>(32 * warp_id + 16 - max_seq_kv_offset);
    v_srsrc[0] = (nm_filter == 16) ? v_root[0] : v_root[0] + (warp_id * 2) * 16 * v_row_stride * sizeof(Element);
    nm_filter = (nm_filter == 16) ? nm_filter_warp0_tile1 : nm_filter;
    v_srsrc[3] = v_srsrc[3] + ((max_seq_kv_offset % 128 == 0) ? 0: (nm_filter << 8));
    __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds+v_lds_write_bytes, 0, true, false, false, false, false);

    // tile2: 行 [warp_id*32+16, warp_id*32+32)
    int nm_filter_warp0_tile2 = inline_min_max<0, 16>(32 - max_seq_kv_offset);
    nm_filter = inline_min_max<0, 16>(32 * warp_id + 32 - max_seq_kv_offset);
    v_srsrc[0] = (nm_filter == 16) ? v_root[0] : v_root[0] + (warp_id * 2 + 1) * 16 * v_row_stride * sizeof(Element);
    nm_filter = (nm_filter == 16) ? nm_filter_warp0_tile2 : nm_filter;
    v_srsrc[3] = ((max_seq_kv_offset % 128 == 0) ? 0: (nm_filter << 8));
    __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds+v_lds_write_bytes + (128 * 16 >> 1), 0, true, false, false, false, false);
#endif
}

// B64 V tile: 4 个 wave 各取一个 16 行 slice. 这里只取低 128 列,
// 高 128 列通过第二次调用 (v_ptr+128) 复用同一个 8KB stage.
template<bool Is_even_MN, int kBlockN, int kHeadDim, int WARP_N, typename Element>
__forceinline__ __device__ void fp8_prefetch_v_to_lds_b64(
    Element* v_ptr,
    int8_t* v_lds,
    int warp_id,
    int v_row_stride,
    int max_seq_kv_offset
) {
    static_assert(kBlockN == 64 && kHeadDim == 128,
                  "D256 fp8 streaming uses B64/128-column V halves");
    vec4_uint v_root = prepare_for_matrix_load<kHeadDim, Element>(v_ptr);
    vec4_uint v_srsrc;
    v_srsrc[0] = v_root[0];
    v_srsrc[1] = v_root[1];
    v_srsrc[2] = v_row_stride;
    v_srsrc[3] = 0;

    const int v_lds_mls_offset = warp_id * 1024;
    const int v_row = warp_id * 16;

    if constexpr (Is_even_MN) {
        v_srsrc[3] = 0;
        v_srsrc[0] = v_root[0] + v_row * v_row_stride * sizeof(Element);
        __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds + v_lds_mls_offset, 0, true, false, false, false, false);
    } else {
        const bool has_tail = max_seq_kv_offset % 64 != 0;
        const int first_group_filter = inline_min_max<0, 16>(16 - max_seq_kv_offset);
        int nm_filter = inline_min_max<0, 16>(v_row + 16 - max_seq_kv_offset);
        int v_load_row = has_tail && nm_filter == 16 ? 0 : v_row;
        if (has_tail && nm_filter == 16) nm_filter = min(first_group_filter, 15);
        v_srsrc[0] = v_root[0] + v_load_row * v_row_stride * sizeof(Element);
        v_srsrc[3] = has_tail ? nm_filter << 8 : 0;
        __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds + v_lds_mls_offset, 0, true, false, false, false, false);
    }
    __builtin_amdgcn_sched_barrier(0);
}

// 完整 256 列 V tile: 低 128 列写到 v_lds + 0, 高 128 列写到 v_lds + 8192.
// 两半共用同一个 row filter 和 MLS descriptor, 一次 prefetch 发两条请求.
template<bool Is_even_MN, int kBlockN, int kHeadDim, int WARP_N, typename Element>
__forceinline__ __device__ void fp8_prefetch_v_to_lds_d256(
    Element* v_ptr,
    int8_t* v_lds,
    int warp_id,
    int v_row_stride,
    int max_seq_kv_offset
) {
    static_assert(kBlockN == 64 && kHeadDim == 128,
                  "D256 fp8 V tile uses two 128-column halves");
    vec4_uint v_root = prepare_for_matrix_load<kHeadDim, Element>(v_ptr);
    vec4_uint v_srsrc;
    v_srsrc[0] = v_root[0];
    v_srsrc[1] = v_root[1];
    v_srsrc[2] = v_row_stride;
    v_srsrc[3] = 0;

    const int v_lds_mls_offset = warp_id * 1024;
    const int v_row = warp_id * 16;
    int v_load_row = v_row;

    if constexpr (Is_even_MN) {
        v_srsrc[3] = 0;
    } else {
        const bool has_tail = max_seq_kv_offset % 64 != 0;
        const int first_group_filter = inline_min_max<0, 16>(16 - max_seq_kv_offset);
        int nm_filter = inline_min_max<0, 16>(v_row + 16 - max_seq_kv_offset);
        v_load_row = has_tail && nm_filter == 16 ? 0 : v_row;
        if (has_tail && nm_filter == 16) nm_filter = min(first_group_filter, 15);
        v_srsrc[3] = has_tail ? nm_filter << 8 : 0;
    }

    const uint64_t v_root_addr = *(uint64_t*)&v_root;
    const int64_t row_offset =
        int64_t(v_load_row) * int64_t(v_row_stride) * int64_t(sizeof(Element));
    *(uint64_t*)&v_srsrc = VA_LIMIT_BITS(v_root_addr + row_offset);
    __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds + v_lds_mls_offset, 0, true, false, false, false, false);

    *(uint64_t*)&v_srsrc = VA_LIMIT_BITS(
        v_root_addr + row_offset + int64_t(128) * int64_t(sizeof(Element)));
    __builtin_hcu_matrix_load_128x16_b8(v_srsrc, v_lds + 8192 + v_lds_mls_offset, 0, true, false, false, false, false);

    __builtin_amdgcn_sched_barrier(0);
}
