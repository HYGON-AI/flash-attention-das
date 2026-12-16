/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 ******************************************************************************/

#include "flash_fwd_launch_template.h"

#if defined(__gfx936__)
namespace flash {

// gfx936 BF16 varlen forward. Only tiles admitted by the existing FP32
// fixed-shift range check may use this pipeline. No backward entry uses it.
template<int row, int src_col, int dst_slot, typename Tensor0, typename Tensor1>
__forceinline__ __device__ void __ds_read_m32x16_row_col_slot(Tensor0& src, Tensor1& dst) {
    auto lds = reinterpret_cast<__fp16 *>(src.data().get());
    auto layout = src.layout();
    constexpr short offset = layout(0, row, src_col) * 2;
    auto d = __builtin_amdgcn_ds_read_m32x16f16((__attribute__((address_space(3))) __fp16*)(lds), offset);
    uint16_t * d_ptr = reinterpret_cast<uint16_t*>(&d);
    uint16_t * dst_ptr = reinterpret_cast<uint16_t*>(&(dst(0, row, dst_slot)));
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst_ptr[i] = d_ptr[i];
}

template<const int COUNT>
__forceinline__ __device__ void s_waitcnt_lgkm0_nobarrier() {
    __builtin_amdgcn_sched_barrier(0);
    __builtin_amdgcn_s_waitcnt(0x0070 | (COUNT & 0xf));
    __builtin_amdgcn_sched_barrier(0);
}

__forceinline__ __device__ void s_barrier_gfx936() {
    __builtin_amdgcn_sched_barrier(0);
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_sched_barrier(0);
}

template<const int COUNT>
__forceinline__ __device__ void s_waitcnt_lgkm0() {
    __builtin_amdgcn_sched_barrier(0);
    __builtin_amdgcn_s_waitcnt(0x0070 | (COUNT & 0xf));
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_sched_barrier(0);
}
// Compact 1-VGPR-voffset DMA buffer for gfx936 kLongContext:
// replaces 4x per-stage VGPR offset_vs_[4] (8 VGPRs across K+V) with 1 VGPR + SGPR stage stride.
template <bool IsKey>
struct DmaBufferGfx936 {
    uint32x4_t global_addr_;
    int offset_s_;
    int offset_v0_;
    int interior_offset_;
    int stage_stride_bytes_;
    static constexpr int kStages = 4;
    int dst_addrs_[kStages];
    static constexpr int warp_size = 64;
    static constexpr int element_size = 2;
    static constexpr int elements_per_thread = 8;
    static constexpr int bytes_per_warp = warp_size * elements_per_thread * element_size;
    static constexpr int mma_k = 4 * warp_size * elements_per_thread;

    __device__ DmaBufferGfx936(
        void* src,
        void* dst,
        const int offset_s,
        const int row_stride)
        : offset_s_(offset_s * element_size) {
        uint64_t* ptr = reinterpret_cast<uint64_t*>(&global_addr_);
        *ptr = reinterpret_cast<uint64_t>(src);
        *ptr += 0x4100000000000000ull;
        ptr[1] = 0x0002000080000000ull;

        int tidx = threadIdx.x;
        int warp_id = __builtin_amdgcn_readfirstlane(tidx / warp_size);
        int lane = tidx % warp_size;
        if constexpr (IsKey) {
            const int row = (tidx % 16) * 4 + warp_id;
            offset_v0_ = (row * row_stride + lane / 16 * elements_per_thread) * element_size;
            // Interior K tiles exchange row bits 0 and 5 to match the paired PV conversion.
            const int src_row = row ^ (((row ^ (row >> 5)) & 1) * 33);
            interior_offset_ = (src_row * row_stride + lane / 16 * elements_per_thread) * element_size;
            stage_stride_bytes_ = 32 * element_size;
        } else {
            int row = lane / 4;
            int col = tidx % 4;
            int col_offset = col * elements_per_thread + warp_id * 32;
            offset_v0_ = (row * row_stride + col_offset) * element_size;
            stage_stride_bytes_ = __builtin_amdgcn_readfirstlane(16 * row_stride * element_size);
        }

        int dst_base = static_cast<int>(reinterpret_cast<uint64_t>(dst));
        for (int k_idx = 0; k_idx < kStages; ++k_idx) {
            dst_addrs_[k_idx] = dst_base + warp_id * bytes_per_warp + k_idx * mma_k * element_size;
        }
    }

    inline __device__ void offset(int i) {
        offset_s_ += i * element_size;
    }

    template <bool Is_even_MN>
    inline __device__ void load(int k_idx, const int max_MN = 0) const {
        int tidx = threadIdx.x;
        int lane = tidx % warp_size;

        int soff = offset_s_ + k_idx * stage_stride_bytes_;
        int offset_v = IsKey && Is_even_MN ? interior_offset_ : offset_v0_;
        if constexpr (!Is_even_MN) {
            const int row = IsKey ? (tidx % 16) * 4 + tidx / warp_size : lane / 4 + k_idx * 16;
            if (row >= max_MN) offset_v = -1;
        }

        asm volatile(
            "s_mov_b32 m0, %1 \n\t"
            "buffer_load_dwordx4 %0, %2, %3, offen offset:0, lds\n" ::"v"(offset_v),
            "s"(dst_addrs_[k_idx]), "s"(global_addr_), "s"(soff)
        :);
    }
};

template<int Row, typename Scores, typename Probs, typename Fold>
__device__ __forceinline__ void fixed_shift_exp_pack_row(
    const Scores& scores, Probs& probs, float scale, Fold fold) {
    static_assert(Row == 0 || Row == 1);
    static_assert(decltype(size<0>(scores))::value == 2 && decltype(size<1>(scores))::value == 16);
    using Pair = float __attribute__((ext_vector_type(2)));
    const Pair scales = {scale, scale};
    auto scaled = [&](int col) {
        return __builtin_hcu_pk_mul_f32(Pair{scores(Row, col), scores(Row, col + 4)}, scales);
    };
    auto round_pair = [](float a, float b) {
        const uint64_t bits = uint64_t(__float_as_uint(a)) | (uint64_t(__float_as_uint(b)) << 32);
        uint64_t rounded;
        // Bias both nonnegative FP32 probabilities for the BF16 PV input in one instruction.
        static_assert(uint64_t(641u << 15) * 6700417u == 0x0000800000008000ull);
        asm volatile("v_mad_u64_u32 %0, vcc, %1, %2, %3"
            : "=v"(rounded) : "v"(641u << 15), "s"(6700417u), "v"(bits) : "vcc");
        return rounded;
    };
    auto pack = [&](uint32_t lo, uint32_t hi, int col) {
        uint32_t words;
        asm volatile("v_perm_b32 %0, %1, %2, %3"
            : "=v"(words) : "v"(hi), "v"(lo), "s"(0x07060302u));
        probs(Row, col) = hytlass::bfloat16_t::bitcast(uint16_t(words));
        probs(Row, col + 1) = hytlass::bfloat16_t::bitcast(uint16_t(words >> 16));
    };
    Pair left;
    if constexpr (Row == 0) {
        Pair even_lo, even_hi;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const Pair a = scaled(i), b = scaled(i + 8);
            const Pair lo = {__builtin_amdgcn_exp2f(a.x), __builtin_amdgcn_exp2f(a.y)};
            const Pair hi = {__builtin_amdgcn_exp2f(b.x), __builtin_amdgcn_exp2f(b.y)};
            const uint64_t x = round_pair(lo.x, lo.y), y = round_pair(hi.x, hi.y);
            const int col = (i & 2) + 8 * (i & 1);
            pack(uint32_t(x), uint32_t(y), col);
            pack(uint32_t(x >> 32), uint32_t(y >> 32), col + 4);
            if ((i & 1) == 0) {
                even_lo = lo;
                even_hi = hi;
            } else {
                const Pair sum = __builtin_hcu_pk_add_f32(__builtin_hcu_pk_add_f32(lo, even_lo),
                                                          __builtin_hcu_pk_add_f32(hi, even_hi));
                if (i == 1) left = sum;
                else fold(Row, __builtin_hcu_pk_add_f32(left, sum));
            }
        }
    } else {
        // Issue independent exponentials from the second row between the paired FP32 multiplies.
        #pragma unroll
        for (int i = 0; i < 4; i += 2) {
            if (i == 2) __builtin_amdgcn_s_setprio(1);
            const Pair a = scaled(i), b = scaled(i + 8);
            const float x0 = __builtin_amdgcn_exp2f(a.x), x4 = __builtin_amdgcn_exp2f(a.y);
            const Pair c = scaled(i + 1);
            const float x8 = __builtin_amdgcn_exp2f(b.x);
            const Pair d = scaled(i + 9);
            const float x12 = __builtin_amdgcn_exp2f(b.y);
            const uint64_t xlo = round_pair(x4, x0);
            const float y0 = __builtin_amdgcn_exp2f(c.x);
            const uint64_t xhi = round_pair(x12, x8);
            const float y4 = __builtin_amdgcn_exp2f(c.y);
            pack(uint32_t(xlo), uint32_t(xhi), i + 4);
            const float y8 = __builtin_amdgcn_exp2f(d.x);
            pack(uint32_t(xlo >> 32), uint32_t(xhi >> 32), i);
            const float y12 = __builtin_amdgcn_exp2f(d.y);
            const uint64_t ylo = round_pair(y4, y0), yhi = round_pair(y12, y8);
            pack(uint32_t(ylo), uint32_t(yhi), i + 12);
            pack(uint32_t(ylo >> 32), uint32_t(yhi >> 32), i + 8);
            const Pair sum = __builtin_hcu_pk_add_f32(__builtin_hcu_pk_add_f32(Pair{y4, y0}, Pair{x4, x0}),
                                                      __builtin_hcu_pk_add_f32(Pair{y12, y8}, Pair{x12, x8}));
            if (i == 0) left = sum;
            else fold(Row, __builtin_hcu_pk_add_f32(left, sum));
        }
    }
}

template<int First = 0, int Last = 4, int BeginRow = 0, int EndRow = -1, typename TensorA, typename TensorB, typename TensorC>
__forceinline__ __device__ void gemm_qk_a0_gfx936(TensorA const& A, TensorB const& B, TensorC &C) {
    using Element = typename TensorA::value_type;
    static_assert(std::is_same_v<Element, hytlass::bfloat16_t>);
    using v4f = float __attribute__((ext_vector_type(4)));
    using bf16x4 = __bf16 __attribute__((ext_vector_type(4)));
    constexpr int M = decltype(size<1>(C))::value;
    constexpr int last_row = EndRow < 0 ? M : EndRow;
    static_assert(0 <= BeginRow && BeginRow <= last_row && last_row <= M);
    #pragma unroll
    for (int m = BeginRow; m < last_row; ++m) {
        bf16x4 a0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            reinterpret_cast<uint16_t*>(&a0)[i] = reinterpret_cast<uint16_t const&>(A(i, m));
        }
        #pragma unroll
        for (int n = First; n < Last; ++n) {
            bf16x4 bn;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                reinterpret_cast<uint16_t*>(&bn)[i] = reinterpret_cast<uint16_t const&>(B(8 * n + i, 0));
            }
            v4f c{C(n, m, 0), C(n + 4, m, 0), C(n + 8, m, 0), C(n + 12, m, 0)};
            v4f d = __builtin_hcu_mmac_f32_16x16x16bf16(a0, bn, c);
            C(n, m, 0) = d.x; C(n + 4, m, 0) = d.y; C(n + 8, m, 0) = d.z; C(n + 12, m, 0) = d.w;
        }
    }
}

template<int NSlice, int BeginRow = 0, int EndRow = -1, typename TensorA, typename TensorB, typename TensorC>
__forceinline__ __device__ void gemm_qk_a1_slice_gfx936(TensorA const& A, TensorB const& B, TensorC &C) {
    using Element = typename TensorA::value_type;
    static_assert(std::is_same_v<Element, hytlass::bfloat16_t>);
    using v4f = float __attribute__((ext_vector_type(4)));
    using bf16x4 = __bf16 __attribute__((ext_vector_type(4)));
    constexpr int M = decltype(size<1>(C))::value;
    constexpr int last_row = EndRow < 0 ? M : EndRow;
    static_assert(0 <= BeginRow && BeginRow <= last_row && last_row <= M);
    #pragma unroll
    for (int m = BeginRow; m < last_row; ++m) {
        bf16x4 a1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            reinterpret_cast<uint16_t*>(&a1)[i] = reinterpret_cast<uint16_t const&>(A(4 + i, m));
        }
        bf16x4 bn;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            reinterpret_cast<uint16_t*>(&bn)[i] = reinterpret_cast<uint16_t const&>(B(8 * NSlice + 4 + i, 0));
        }
        v4f c{C(NSlice, m, 0), C(NSlice + 4, m, 0), C(NSlice + 8, m, 0), C(NSlice + 12, m, 0)};
        v4f d = __builtin_hcu_mmac_f32_16x16x16bf16(a1, bn, c);
        C(NSlice, m, 0) = d.x; C(NSlice + 4, m, 0) = d.y; C(NSlice + 8, m, 0) = d.z; C(NSlice + 12, m, 0) = d.w;
    }
}

template<int NSlice, typename TiledMma, typename TensorA, typename TensorB, typename TensorC>
__forceinline__ __device__ void gemm_pv_slice_gfx936(TiledMma const& mma, TensorA const& A, TensorB const& B, TensorC &C) {
    constexpr int M = decltype(size<1>(C))::value;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        hute::gemm(mma, A(_, m), B(_, NSlice), C(_, m, NSlice));
    }
}

template<typename Kernel_traits, typename Params>
inline __device__ void compute_packed_d128(const Params &params) {
    constexpr bool Is_even_MN = false, Is_even_K = true;
    const int m_block = blockIdx.x, bidh = blockIdx.y, bidb = blockIdx.z;
    const BlockInfo<true> binfo(params, bidb);
    using index_t = typename Kernel_traits::index_t;
    const index_t binfo_q_offset = binfo.q_offset(params.q_batch_stride, params.q_row_stride, bidb);
    const index_t binfo_k_offset = binfo.k_offset(params.k_batch_stride, params.k_row_stride, bidb);
    const index_t binfo_v_offset = binfo.k_offset(params.v_batch_stride, params.v_row_stride, bidb);
    const index_t binfo_o_offset = binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb);
    __syncthreads();
    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    extern __shared__ char smem_[];
    const int tidx = threadIdx.x;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps = Kernel_traits::kNWarps;

    static_assert(kBlockM == 128 && kBlockN == 64 && kHeadDim == 128 && kHeadDimV == 128);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;
    constexpr int n_block_min = 0;
    const int n_block_max = hute::ceil_div(binfo.actual_seqlen_k, kBlockN);
    Tensor mQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.q_ptr)
                                          + binfo_q_offset),
                            make_shape(binfo.actual_seqlen_q, params.h, params.d),
                            make_stride(params.q_row_stride, params.q_head_stride, _1{}));
    Tensor gQ = local_tile(mQ(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{},
                           make_coord(m_block, 0));  // (kBlockM, kHeadDim)

    const index_t row_offset_k = binfo_k_offset + (bidh / params.h_h_k_ratio) * params.k_head_stride;
    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr) + row_offset_k),
                            Shape<Int<kBlockN>, Int<kHeadDim>>{},
                            make_stride(params.k_row_stride, _1{}));

    const index_t row_offset_v = binfo_v_offset + (bidh / params.h_h_k_ratio) * params.v_head_stride;
    Tensor gV = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.v_ptr) + row_offset_v),
                            Shape<Int<kBlockN>, Int<kHeadDimV>>{},
                            make_stride(params.v_row_stride, _1{}));

    Tensor sK = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename Kernel_traits::SmemLayoutK{});
    Tensor sV = make_tensor(sK.data(), typename Kernel_traits::SmemLayoutV{});
    Tensor sVt = make_tensor(sV.data(), typename Kernel_traits::SmemLayoutVtransposed{});
    Tensor sVtSplit = make_tensor(sV.data(), typename Kernel_traits::SmemLayoutVtransSplit{});

    typename Kernel_traits::TiledMma16x64  tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    typename Kernel_traits::TiledMma16x32 tiled_mma_for_gemm1;
    auto thr_mma_for_gemm1 = tiled_mma_for_gemm1.get_thread_slice(tidx);
    Tensor tGrQ  = thr_mma.partition_fragment_A(gQ);                           // (MMA,MMA_M,MMA_K)
    Tensor tSrK_full  = thr_mma.partition_fragment_B(gK);                      // (MMA,MMA_N,MMA_K)
    Tensor tOrVt_full = thr_mma_for_gemm1.partition_fragment_B(sVt);           // (MMA, MMA_K,MMA_N)
    Tensor tSrK = make_tensor<Element>(make_shape(shape<0>(tSrK_full), shape<1>(tSrK_full), Int<2>{}));
    Tensor tOrVt = make_tensor<Element>(make_shape(shape<0>(tOrVt_full), shape<1>(tOrVt_full), Int<2>{}));

    auto gmem_tiled_copy_Q = make_tiled_copy_A(Copy_Atom<DefaultCopy, Element>{}, tiled_mma);
    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSgQ = gmem_thr_copy_Q.partition_S(gQ);

    auto smem_tiled_copy_K = make_tiled_copy_B(Copy_Atom<DefaultCopy, Element>{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tSsK = smem_thr_copy_K.partition_S(sK);

    auto smem_tiled_copy_V = make_tiled_copy_B(Copy_Atom<flash::hytlass_ext::GFX928_DS_READ_DS_M32x16_B16, Element>{}, tiled_mma_for_gemm1);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt8x64 = smem_thr_copy_V.partition_S(sVtSplit);
    Tensor tOsVt = make_tensor(tOsVt8x64.data(), convert_layout_B_rowcol_<_16x128, kHeadDimV/32>(tOsVt8x64.layout()));

    // Construct identity layout for sQ and sK
    Tensor cQ = make_identity_tensor(make_shape(size<0>(gQ), size<1>(gQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)

    // Repeat the partitioning with identity layouts
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)

    // Allocate predicate tensors for k
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tSgQ)));
    flash::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_Q, tSgQ, tGrQ, tQcQ, tQpQ, binfo.actual_seqlen_q - m_block * kBlockM);

    int n_block = n_block_max - 1;
    Tensor acc_o = partition_fragment_C(tiled_mma_for_gemm1, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K
    clear(acc_o);

    flash::Softmax<size<1>(acc_o), true, true> softmax;
    flash::Mask<false, false, false> mask(binfo.actual_seqlen_k, binfo.actual_seqlen_q,
                                          params.window_size_left, params.window_size_right, 0.0f);
    DmaBufferGfx936<true> buffer_k(gK.data().get(), sK.data().get(),
                                  (n_block_max - 1) * kBlockN * params.k_row_stride, params.k_row_stride);
    DmaBufferGfx936<false> buffer_v(gV.data().get(), sV.data().get(),
                                   (n_block_max - 1) * kBlockN * params.v_row_stride, params.v_row_stride);

    // Use four DMA stages for the first K tile.
    buffer_k.template load<Is_even_MN>(0, binfo.actual_seqlen_k - n_block * kBlockN);
    buffer_k.template load<Is_even_MN>(1, binfo.actual_seqlen_k - n_block * kBlockN);
    buffer_k.template load<Is_even_MN>(2, binfo.actual_seqlen_k - n_block * kBlockN);
    Tensor tSrK_copy_view = smem_thr_copy_K.retile_D(tSrK);
    Tensor tOrVt_copy_view = smem_thr_copy_V.retile_D(tOrVt);
    s_waitcnt_lgkm0<2>();
    hute::copy(smem_tiled_copy_K, tSsK(_, _, 0), tSrK_copy_view(_, _, 0));
    buffer_k.template load<Is_even_MN>(3, binfo.actual_seqlen_k - n_block * kBlockN);

    // First tile may be partial. Preserve the original FP32 normalization and mask.
    {
        Tensor acc_s_ori = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(acc_s_ori);
        const bool has_next = (n_block > n_block_min);
        const int cur_tail_k = binfo.actual_seqlen_k - n_block * kBlockN;

        // QK_0: wait K1, load V0, read K1, MMA K0 (split wait K2 before last slice).
        s_waitcnt_lgkm0<2>();
        __builtin_amdgcn_s_setprio(2);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 1), tSrK_copy_view(_, 0, 1));
        buffer_v.template load<Is_even_MN>(0, cur_tail_k);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 1), tSrK_copy_view(_, 1, 1));
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 1), tSrK_copy_view(_, 2, 1));
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 1), tSrK_copy_view(_, 3, 1));
        gemm_qk_a0_gfx936(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        s_waitcnt_lgkm0_nobarrier<2>();
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        s_barrier_gfx936();

        // QK_1: interleave K2 ds_read + V1 load with MMA K1, wait K3.
        gemm_qk_a0_gfx936(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 2), tSrK_copy_view(_, 0, 0));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 2), tSrK_copy_view(_, 1, 0));
        buffer_v.template load<Is_even_MN>(1, cur_tail_k);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 2), tSrK_copy_view(_, 2, 0));
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 2), tSrK_copy_view(_, 3, 0));
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        s_waitcnt_lgkm0<2>();

        // QK_2: interleave K3 ds_read + V2 load with MMA K2, wait V0.
        gemm_qk_a0_gfx936(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 3), tSrK_copy_view(_, 0, 1));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 3), tSrK_copy_view(_, 1, 1));
        buffer_v.template load<Is_even_MN>(2, cur_tail_k);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 3), tSrK_copy_view(_, 2, 1));
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 3), tSrK_copy_view(_, 3, 1));
        s_waitcnt_lgkm0_nobarrier<2>();
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        s_barrier_gfx936();

        // QK_3: MMA K3 interleaved with LDS read V0.
        gemm_qk_a0_gfx936(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<1, 0, 0>(tOsVt, tOrVt_copy_view);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<2, 0, 0>(tOsVt, tOrVt_copy_view);
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<3, 0, 0>(tOsVt, tOrVt_copy_view);
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<0, 0, 0>(tOsVt, tOrVt_copy_view);

        Tensor acc_s = make_tensor(acc_s_ori.data(), convert_layout_acc(acc_s_ori.layout()));

        {
            const int wave_id = (tidx >> 6);
            const int row_idx_offset_in_block = (tidx & 15) + (wave_id << 4);
            const int row_idx_offset_ = m_block * kBlockM + row_idx_offset_in_block;
            mask.template apply_mask_continuous<false, Is_even_MN>(
                acc_s, n_block * kBlockN, row_idx_offset_, (kNWarps << 4)
            );
        }

        auto after_max_fn = [&]() {
            buffer_v.template load<Is_even_MN>(3, cur_tail_k);
        };
        auto mid_exp2_fn = [&]() {
            s_waitcnt_lgkm0<2>();
            if (has_next) {
                buffer_k.offset(-kBlockN * params.k_row_stride);
                buffer_v.offset(-kBlockN * params.v_row_stride);
                buffer_k.template load</*Is_even_MN=*/true>(0);
            }
            __ds_read_m32x16_row_col_slot<1, 1, 1>(tOsVt, tOrVt_copy_view);
            __ds_read_m32x16_row_col_slot<0, 1, 1>(tOsVt, tOrVt_copy_view);
            __ds_read_m32x16_row_col_slot<3, 1, 1>(tOsVt, tOrVt_copy_view);
            __ds_read_m32x16_row_col_slot<2, 1, 1>(tOsVt, tOrVt_copy_view);
        };
        after_max_fn();
        __builtin_amdgcn_s_setprio(0);
        mid_exp2_fn();
        softmax.template softmax_rescale_o<true, false>(acc_s, acc_o, params.scale_softmax_log2);
        Tensor rP = flash::convert_type<Element>(acc_s);

        __builtin_amdgcn_s_setprio(1);
        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        if (has_next) { s_waitcnt_lgkm0_nobarrier<2>(); } else { s_waitcnt_lgkm0_nobarrier<1>(); }
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        s_barrier_gfx936();
        if (has_next) { buffer_k.template load</*Is_even_MN=*/true>(1); }
        __ds_read_m32x16_row_col_slot<0, 2, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<1, 2, 0>(tOsVt, tOrVt_copy_view);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        __ds_read_m32x16_row_col_slot<2, 2, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<3, 2, 0>(tOsVt, tOrVt_copy_view);

        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        if (has_next) {
            s_waitcnt_lgkm0<2>();
            buffer_k.template load</*Is_even_MN=*/true>(2);
        } else {
            s_waitcnt_lgkm0<0>();
        }
        __ds_read_m32x16_row_col_slot<0, 3, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<1, 3, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<2, 3, 1>(tOsVt, tOrVt_copy_view);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        __ds_read_m32x16_row_col_slot<3, 3, 1>(tOsVt, tOrVt_copy_view);

        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        if (has_next) {
            s_waitcnt_lgkm0_nobarrier<2>();
            gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
            s_barrier_gfx936();
            hute::copy(smem_tiled_copy_K, tSsK(_, 0, 0), tSrK_copy_view(_, 0, 0));
            hute::copy(smem_tiled_copy_K, tSsK(_, 1, 0), tSrK_copy_view(_, 1, 0));
            hute::copy(smem_tiled_copy_K, tSsK(_, 2, 0), tSrK_copy_view(_, 2, 0));
            hute::copy(smem_tiled_copy_K, tSsK(_, 3, 0), tSrK_copy_view(_, 3, 0));
        } else {
            gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        }

        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        if (has_next) { buffer_k.template load</*Is_even_MN=*/true>(3); }
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        --n_block;
    }

    Tensor next_scores = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
    // Keep the zero operand for the first QK MMAC live across K/V tiles.
    float zero_acc = 0.0f;
    asm("" : "+s"(zero_acc));
    auto start_qk = [&]() {
        #pragma unroll
        for (int i = 0; i < size(next_scores); ++i) next_scores(i) = zero_acc;
        gemm_qk_a0_gfx936(tGrQ(_, _, 0), tSrK(_, _, 0), next_scores);
    };
    if (n_block >= n_block_min) start_qk();
    using RowPair = __attribute__((ext_vector_type(2))) float;
    float delayed = 0.0f;
    RowPair sums = {softmax.row_sum(0), softmax.row_sum(1)};
    for (; n_block > n_block_min; --n_block) {
        Tensor acc_s_ori = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        hute::copy(next_scores, acc_s_ori);

        // QK_0
        s_waitcnt_lgkm0<2>();
        __builtin_amdgcn_s_setprio(2);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 1), tSrK_copy_view(_, 0, 1));
        buffer_v.template load</*Is_even_MN=*/true>(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 1), tSrK_copy_view(_, 1, 1));
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 1), tSrK_copy_view(_, 2, 1));
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 1), tSrK_copy_view(_, 3, 1));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        s_waitcnt_lgkm0_nobarrier<2>();
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        s_barrier_gfx936();

        // QK_1
        buffer_v.template load</*Is_even_MN=*/true>(1);
        gemm_qk_a0_gfx936(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 2), tSrK_copy_view(_, 0, 0));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 2), tSrK_copy_view(_, 1, 0));
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 2), tSrK_copy_view(_, 2, 0));
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 2), tSrK_copy_view(_, 3, 0));
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        s_waitcnt_lgkm0<2>();

        // QK_2
        buffer_v.template load</*Is_even_MN=*/true>(2);
        gemm_qk_a0_gfx936(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 3), tSrK_copy_view(_, 0, 1));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 3), tSrK_copy_view(_, 1, 1));
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 3), tSrK_copy_view(_, 2, 1));
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 3), tSrK_copy_view(_, 3, 1));
        s_waitcnt_lgkm0_nobarrier<2>();
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        s_barrier_gfx936();

        Tensor acc_s = make_tensor(acc_s_ori.data(), convert_layout_acc(acc_s_ori.layout()));
        auto save = [&](int row, RowPair tile) {
            // Complete the previous row's deferred add while accumulating the other row.
            RowPair terms = row == 0 ? RowPair{tile.y, delayed} : RowPair{delayed, tile.x};
            sums = __builtin_hcu_pk_add_f32(terms, sums);
            delayed = row == 0 ? tile.x : tile.y;
        };
        Tensor staged_p = make_tensor<Element>(layout(acc_s));
        auto after_max_fn = [&]() {
            buffer_v.template load</*Is_even_MN=*/true>(3);
        };
        auto mid_exp2_fn = [&]() {
            s_waitcnt_lgkm0<2>();
            buffer_k.offset(-kBlockN * params.k_row_stride);
            buffer_v.offset(-kBlockN * params.v_row_stride);
            buffer_k.template load</*Is_even_MN=*/true>(0);
            __ds_read_m32x16_row_col_slot<1, 1, 1>(tOsVt, tOrVt_copy_view);
            __ds_read_m32x16_row_col_slot<0, 1, 1>(tOsVt, tOrVt_copy_view);
            __ds_read_m32x16_row_col_slot<3, 1, 1>(tOsVt, tOrVt_copy_view);
            __ds_read_m32x16_row_col_slot<2, 1, 1>(tOsVt, tOrVt_copy_view);
        };
        // Finish one independent Q row before the other to overlap FP32 exponentials with QK.
        auto finish_qk_row = [&](auto r) {
            constexpr int row = decltype(r)::value;
            gemm_qk_a0_gfx936<0, 4, row, row + 1>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
            gemm_qk_a1_slice_gfx936<0, row, row + 1>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
            gemm_qk_a1_slice_gfx936<1, row, row + 1>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
            gemm_qk_a1_slice_gfx936<2, row, row + 1>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
            gemm_qk_a1_slice_gfx936<3, row, row + 1>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        };
        after_max_fn();
        finish_qk_row(Int<0>{});
        __ds_read_m32x16_row_col_slot<0, 0, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<1, 0, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<2, 0, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<3, 0, 0>(tOsVt, tOrVt_copy_view);
        const auto rc = flash::convert_layout_acc_rowcol(acc_s.layout());
        Tensor scores = make_tensor(acc_s.data(), rc);
        Tensor probs = make_tensor(staged_p.data(), rc);
        flash::fixed_shift_exp_pack_row<0>(scores, probs, params.scale_softmax_log2, save);
        __builtin_amdgcn_sched_barrier(0);
        mid_exp2_fn();
        finish_qk_row(Int<1>{});
        __builtin_amdgcn_s_setprio(0);
        flash::fixed_shift_exp_pack_row<1>(scores, probs, params.scale_softmax_log2, save);
        Tensor rP = staged_p;
        // PV_0
        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        s_waitcnt_lgkm0<2>();
        buffer_k.template load</*Is_even_MN=*/true>(1);
        __ds_read_m32x16_row_col_slot<0, 2, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<1, 2, 0>(tOsVt, tOrVt_copy_view);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        __ds_read_m32x16_row_col_slot<2, 2, 0>(tOsVt, tOrVt_copy_view);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        __ds_read_m32x16_row_col_slot<3, 2, 0>(tOsVt, tOrVt_copy_view);

        // PV_1
        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        s_waitcnt_lgkm0<2>();
        buffer_k.template load</*Is_even_MN=*/true>(2);
        __ds_read_m32x16_row_col_slot<0, 3, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<1, 3, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<2, 3, 1>(tOsVt, tOrVt_copy_view);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        __ds_read_m32x16_row_col_slot<3, 3, 1>(tOsVt, tOrVt_copy_view);

        // PV_2
        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        s_waitcnt_lgkm0<2>();
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 0), tSrK_copy_view(_, 0, 0));
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 0), tSrK_copy_view(_, 1, 0));

        // PV_3
        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 0), tSrK_copy_view(_, 2, 0));
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 0), tSrK_copy_view(_, 3, 0));
        buffer_k.template load</*Is_even_MN=*/true>(3);
        start_qk();
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
    }

    softmax.row_sum(0) = sums.x;
    softmax.row_sum(1) = sums.y + delayed;

    if (n_block >= n_block_min) {
        Tensor acc_s_ori = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        hute::copy(next_scores, acc_s_ori);

        // QK_0
        s_waitcnt_lgkm0<2>();
        __builtin_amdgcn_s_setprio(2);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 1), tSrK_copy_view(_, 0, 1));
        buffer_v.template load</*Is_even_MN=*/true>(0);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 1), tSrK_copy_view(_, 1, 1));
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 1), tSrK_copy_view(_, 2, 1));
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 1), tSrK_copy_view(_, 3, 1));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        s_waitcnt_lgkm0_nobarrier<2>();
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 0), tSrK(_, _, 0), acc_s_ori);
        s_barrier_gfx936();

        // QK_1
        gemm_qk_a0_gfx936(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 2), tSrK_copy_view(_, 0, 0));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 2), tSrK_copy_view(_, 1, 0));
        buffer_v.template load</*Is_even_MN=*/true>(1);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 2), tSrK_copy_view(_, 2, 0));
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 2), tSrK_copy_view(_, 3, 0));
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 1), tSrK(_, _, 1), acc_s_ori);
        s_waitcnt_lgkm0<2>();

        // QK_2
        gemm_qk_a0_gfx936(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 0, 3), tSrK_copy_view(_, 0, 1));
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 1, 3), tSrK_copy_view(_, 1, 1));
        buffer_v.template load</*Is_even_MN=*/true>(2);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 2, 3), tSrK_copy_view(_, 2, 1));
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        hute::copy(smem_tiled_copy_K, tSsK(_, 3, 3), tSrK_copy_view(_, 3, 1));
        s_waitcnt_lgkm0_nobarrier<2>();
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 2), tSrK(_, _, 0), acc_s_ori);
        s_barrier_gfx936();

        // QK_3
        gemm_qk_a0_gfx936(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        gemm_qk_a1_slice_gfx936<0>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<1, 0, 0>(tOsVt, tOrVt_copy_view);
        gemm_qk_a1_slice_gfx936<1>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<2, 0, 0>(tOsVt, tOrVt_copy_view);
        gemm_qk_a1_slice_gfx936<2>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<3, 0, 0>(tOsVt, tOrVt_copy_view);
        gemm_qk_a1_slice_gfx936<3>(tGrQ(_, _, 3), tSrK(_, _, 1), acc_s_ori);
        __ds_read_m32x16_row_col_slot<0, 0, 0>(tOsVt, tOrVt_copy_view);

        Tensor acc_s = make_tensor(acc_s_ori.data(), convert_layout_acc(acc_s_ori.layout()));

        buffer_v.template load<true>(3);
        __builtin_amdgcn_s_setprio(0);
        s_waitcnt_lgkm0<2>();
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        // The final K block uses the same permutation as the interior. Restore columns for the epilogue.
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 1; j < 8; j += 2) {
                const float t = scores(i, j);
                scores(i, j) = scores(i, j + 7);
                scores(i, j + 7) = t;
            }
        }
        flash::generic_sm_exp_sum_balanced(scores, softmax.row_max, softmax.row_sum, params.scale_softmax_log2);
        __ds_read_m32x16_row_col_slot<1, 1, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<0, 1, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<3, 1, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<2, 1, 1>(tOsVt, tOrVt_copy_view);
        Tensor rP = flash::convert_type<Element>(acc_s);
        __builtin_amdgcn_s_setprio(1);
        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        s_waitcnt_lgkm0_nobarrier<1>();
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        s_barrier_gfx936();
        __ds_read_m32x16_row_col_slot<0, 2, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<1, 2, 0>(tOsVt, tOrVt_copy_view);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 0), tOrVt(_, _, 0), acc_o);
        __ds_read_m32x16_row_col_slot<2, 2, 0>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<3, 2, 0>(tOsVt, tOrVt_copy_view);

        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        s_waitcnt_lgkm0<0>();
        __ds_read_m32x16_row_col_slot<0, 3, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<1, 3, 1>(tOsVt, tOrVt_copy_view);
        __ds_read_m32x16_row_col_slot<2, 3, 1>(tOsVt, tOrVt_copy_view);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 1), tOrVt(_, _, 1), acc_o);
        __ds_read_m32x16_row_col_slot<3, 3, 1>(tOsVt, tOrVt_copy_view);

        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 2), tOrVt(_, _, 0), acc_o);
        gemm_pv_slice_gfx936<0>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<1>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<2>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
        gemm_pv_slice_gfx936<3>(tiled_mma_for_gemm1, rP(_, _, 3), tOrVt(_, _, 1), acc_o);
    }
    __builtin_amdgcn_s_setprio(0);

    // Epilogue

    auto lse = softmax.template normalize_softmax_lse<false>(acc_o, params.scale_softmax, params.rp_dropout);
    Tensor mO = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.o_ptr) + binfo_o_offset),
                            make_shape(binfo.actual_seqlen_q, params.h, params.d_value),
                            make_stride(params.o_row_stride, params.o_head_stride, _1{}));
    Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDimV>>{});
    Tensor taccOcO = thr_mma.partition_C(caccO);

    const int warpId = tidx / 64;
    const int laneId = tidx % 64;
    Tensor gO = local_tile(mO(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDimV>>{},
                           make_coord(m_block, 0));
    Tensor gLSE = get_lse_tile<ElementAccum, Params, kBlockM, Is_even_MN>(params, bidb, bidh, m_block, binfo);
    if (get<1>(taccOcO(0)) == 0) {
        #pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            const int row = get<0>(taccOcO(0, mi, 0));
            if (row < binfo.actual_seqlen_q - m_block * kBlockM) { gLSE(row) = lse(mi); }
        }
    }
    int row, col;
    #pragma unroll
    for (int mi = 0; mi < size<1>(acc_o); ++mi) {
        row = (mi*kNWarps + warpId) * 16 + (laneId % 16);
        if (Is_even_MN || row < binfo.actual_seqlen_q - m_block * kBlockM) {
            #pragma unroll
            for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                col = (laneId / 16) + ni * 32;
                #pragma unroll
                for (int ei = 0; ei < size<0>(acc_o); ++ei) {
                    if (Is_even_K || col < params.d_value) {
                        gO(row, col) = flash::convert_type<Element>(acc_o(ei, mi, ni));
                    }
                    col += 4;
                }
            }
        }
    }
}

}  // namespace flash
#endif

enum class D128BatchRoute { Packed, Online, Mixed };

// Use one grid for the entire batch, even when different sequences require
// different math. Ignore padding so that ragged inputs can still use the fast kernel.
static __global__ void classify_d128_batch(Flash_fwd_params params, const float* flags, float* route) {
    const flash::FixedShiftWorkspaceLayout layout(params);
    bool packed = false, online = false;
    for (int batch = 0; batch < params.b; ++batch) {
        const flash::BlockInfo<true> info(params, batch);
        const int tiles = hute::ceil_div(info.actual_seqlen_q, layout.kQueryTile);
        for (int64_t i = threadIdx.x; i < int64_t(params.h) * tiles; i += blockDim.x) {
            const int64_t index = (int64_t(batch) * params.h + i / tiles) * layout.query_tiles + i % tiles;
            const bool safe = flags[index] != 0.f;
            packed |= safe;
            online |= !safe;
        }
    }
    const bool any_packed = __syncthreads_or(packed), any_online = __syncthreads_or(online);
    if (threadIdx.x == 0) {
        const auto mode = any_packed && any_online ? D128BatchRoute::Mixed
                        : any_packed ? D128BatchRoute::Packed : D128BatchRoute::Online;
        *route = static_cast<int>(mode);
    }
}

template<D128BatchRoute Route, typename Traits, typename Online>
static __global__ __launch_bounds__(256)
void flash_fwd_classified_d128(const Flash_fwd_params params) {
#if defined(__gfx936__)
    const flash::FixedShiftWorkspaceLayout layout(params);
    const auto* route_ptr = static_cast<const float*>(params.oaccum_ptr);
    const auto* flags = route_ptr + layout.score_offset(false);
    if (*route_ptr != static_cast<int>(Route)) return;
    const int64_t tile = (int64_t(blockIdx.z) * params.h + blockIdx.y) * layout.query_tiles + blockIdx.x;
    if (Route == D128BatchRoute::Packed || (Route == D128BatchRoute::Mixed && flags[tile] != 0.f)) {
        flash::compute_packed_d128<Traits>(params);
    } else {
        const Flash_fwd_params& original = params;
        flash::compute_attn_16x64_prefetch<Online, false, false, false, false, false, true, false, false>(original);
    }
#endif
}

template<typename Traits>
bool try_packed_d128(const Flash_fwd_params& params, cudaStream_t stream) {
    // Small grids cannot hide the overhead of occasional online tiles.
    const int64_t query_blocks = int64_t(params.h) * hute::ceil_div(params.seqlen_q, 128);
    // Several query heads must share a single KV head.
    const auto alignment = reinterpret_cast<uintptr_t>(params.k_ptr) | reinterpret_cast<uintptr_t>(params.v_ptr);
    if (!params.cu_seqlens_q || params.h_k != 1 || params.h <= 1 || query_blocks < 256
        || (alignment & 15) != 0
        || params.k_row_stride % 8 != 0 || params.v_row_stride % 8 != 0
        || int64_t(params.seqlen_k) * params.v_row_stride >= INT32_MAX / 2
        || int64_t(params.seqlen_k) * params.k_row_stride >= INT32_MAX / 2) {
        return false;
    }
    const flash::FixedShiftWorkspaceLayout layout(params);
    const dim3 grid(layout.query_tiles, params.h, params.b);
    using LongContext = Flash_fwd_kernel_16x64_prefetch_traits<128, 128, 64, 4, typename Traits::Element, 3, false, true>;
    // The original range checks have finished on this stream. Their partial
    // bounds can now store the batch route.
    auto* route_ptr = static_cast<float*>(params.oaccum_ptr);
    auto* flags = route_ptr + layout.score_offset(false);
    classify_d128_batch<<<1, 256, 0, stream>>>(params, flags, route_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    constexpr int smem = Traits::kSmemSize > 16384 ? Traits::kSmemSize : 16384;
    // Uniform batches keep specialized kernels. Mixed batches schedule both kinds of tile together.
    flash_fwd_classified_d128<D128BatchRoute::Packed, LongContext, Traits>
        <<<grid, 256, 16384, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    flash_fwd_classified_d128<D128BatchRoute::Mixed, LongContext, Traits>
        <<<grid, Traits::kNThreads, smem, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    flash_fwd_classified_d128<D128BatchRoute::Online, LongContext, Traits>
        <<<grid, Traits::kNThreads, Traits::kSmemSize, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

template bool try_packed_d128<
    Flash_fwd_kernel_16x64_prefetch_traits<128, 128, 64, 4, hytlass::bfloat16_t, 3, false>>(
    const Flash_fwd_params&, cudaStream_t);
