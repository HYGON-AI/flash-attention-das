// SPDX-License-Identifier: MIT
// Adapted from AITER magi_refiner.cu (2612022108).
/*
Copyright ©  

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>

namespace flash_shared_page {

using s1_shortx4 = short __attribute__((ext_vector_type(4)));
using s1_shortx8 = short __attribute__((ext_vector_type(8)));
using s1_uintx4 = uint32_t __attribute__((ext_vector_type(4)));
using s1_floatx2 = float __attribute__((ext_vector_type(2)));
using s1_floatx4 = float __attribute__((ext_vector_type(4)));
using s1_vec4_uint = uint32_t __attribute__((ext_vector_type(4)));

template <int M_ROWS>
struct SplitSP {
    s1_floatx4 f[M_ROWS][4];
    s1_shortx4 h[M_ROWS][4];
};

static __device__ __forceinline__ s1_floatx4 s1_mmac_bf16_16x16x16(
    s1_shortx4 a, s1_shortx4 b, s1_floatx4 c
) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#else
    return c;
#endif
}

template <int BYTE_OFF>
static __device__ __forceinline__ s1_shortx8 s1_read_m32x16_lds(uint16_t* addr) {
#ifdef __HIP_DEVICE_COMPILE__
    auto v = __builtin_amdgcn_ds_read_m32x16f16(
        (__attribute__((address_space(3))) __fp16*)(addr), BYTE_OFF);
    return *reinterpret_cast<const s1_shortx8*>(&v);
#else
    return {0, 0, 0, 0, 0, 0, 0, 0};
#endif
}

static __device__ __forceinline__ s1_shortx4 s1_cvt_p_tile_fast_rne(s1_floatx4 x) {
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&x);
    uint32_t r0 = u[0] + 0x8000u, r1 = u[1] + 0x8000u, r2 = u[2] + 0x8000u, r3 = u[3] + 0x8000u;
    s1_shortx4 r;
    uint32_t* rp = reinterpret_cast<uint32_t*>(&r);
    rp[0] = __builtin_amdgcn_perm(r1, r0, 0x07060302u);
    rp[1] = __builtin_amdgcn_perm(r3, r2, 0x07060302u);
    return r;
#else
    return {0, 0, 0, 0};
#endif
}

static __device__ __forceinline__ uint16_t s1_f32_to_bf16_half_up(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x8000u;
    return static_cast<uint16_t>(u >> 16);
}

static __device__ __forceinline__ float s1_exp2f(float x) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

static __device__ __forceinline__ int32_t s1_scalar_prefetch_i32(const int32_t* ptr) {
#ifdef __HIP_DEVICE_COMPILE__
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr & 0xffffffffull)));
    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32)));
    uint64_t saddr = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    int32_t res;
    asm volatile("s_load_dword %0, %1, 0x0\n\t" : "=s"(res) : "s"(saddr));
    return res;
#else
    return *ptr;
#endif
}

static __device__ __forceinline__ int32_t s1_scalar_wait_i32(int32_t val) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" : "+s"(val) :: "memory");
#endif
    return val;
}

static __device__ __forceinline__ int32_t s1_scalar_load_i32(const int32_t* ptr) {
#ifdef __HIP_DEVICE_COMPILE__
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr & 0xffffffffull)));
    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32)));
    uint64_t saddr = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    int32_t res;
    asm volatile(
        "s_load_dword %0, %1, 0x0\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        : "=s"(res) : "s"(saddr)
    );
    return res;
#else
    return *ptr;
#endif
}

static __device__ __forceinline__ s1_vec4_uint s1_make_rsrc(const void* base_ptr) {
#ifdef __HIP_DEVICE_COMPILE__
    uint64_t u = reinterpret_cast<uint64_t>(base_ptr);
    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u & 0xffffffffull)));
    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32)));
    s1_vec4_uint r = {lo, hi & 0xFFFFu, 0x80000000u, 0x00020000u};
    return r;
#else
    return {0, 0, 0, 0};
#endif
}

static __device__ __forceinline__ void s1_dma_lds_asm(
    uint32_t m0_val, s1_vec4_uint rsrc, int32_t voff, int32_t soff
) {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(
        "s_mov_b32 m0, %0\n\t"
        "buffer_load_dwordx4 %1, %2, %3 offen offset:0 lds\n\t"
        :
        : "s"(m0_val), "v"(voff), "s"(rsrc), "s"(soff)
    );
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int CNT>
static __device__ __forceinline__ void s1_wait_vmcnt() {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (CNT == 0) __builtin_amdgcn_s_waitcnt(0x0f70);
    else if constexpr (CNT == 1) __builtin_amdgcn_s_waitcnt(0x0f71);
    else if constexpr (CNT == 2) __builtin_amdgcn_s_waitcnt(0x0f72);
    else if constexpr (CNT == 3) __builtin_amdgcn_s_waitcnt(0x0f73);
#endif
}

static __device__ __forceinline__ void s1_cta_barrier() {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_barrier\n\t" ::: "memory");
#endif
}

struct SparseGqa4Params {
    const uint16_t* Q;
    const uint16_t* K;
    const uint16_t* V;
    uint16_t* O;
    float* LSE;
    const int32_t* block_count;
    const int32_t* block_offset;
    int32_t B, Lq, W_max;
    uint32_t n_tiles_x;
    int64_t sq_b, sq_l;
    int64_t sk_b;
    int64_t sv_b;
    int64_t so_b, so_l;
    int64_t slse_b;
    int64_t sbc_b, sbo_b;
    int32_t sq_h, sk_l, sv_l, so_h, slse_h, slse_l, sbc_qb, sbo_qb;
    float scale_log2e;
    float softmax_scale;
};

// 131072 entries (512 KiB) handles up to B=65536 @ Lq=128; larger B safely falls back to USE_SORT=false.
static constexpr uint32_t kGqa4V8MaxSortQb64 = 65536u;
static __device__ uint32_t g_gqa4_v8_sorted_qb64[kGqa4V8MaxSortQb64];

__global__ void sort_qb64_w_desc_v8_kernel(
    const int32_t* block_count, int64_t sbc_b, int32_t sbc_qb,
    int32_t W_max, uint32_t n_qb64, uint32_t total_qb64
) {
    __shared__ uint32_t s_cnt[16][256];
    const int tid = threadIdx.x;
    const uint32_t chunk = (total_qb64 + 255u) >> 8;
    const uint32_t t_beg = tid * chunk;
    const uint32_t t_end = (t_beg + chunk < total_qb64) ? (t_beg + chunk) : total_qb64;

    uint32_t loc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) loc[k] = 0u;

    for (uint32_t t = t_beg; t < t_end; ++t) {
        uint32_t qb64 = t % n_qb64;
        uint32_t b = t / n_qb64;
        int32_t W_raw = block_count[b * sbc_b + static_cast<int64_t>(qb64) * sbc_qb];
        int32_t W = (W_raw < W_max) ? W_raw : W_max;
        if (W < 0) W = 0;
        int32_t bkt = (W_max > 0) ? (15 - (W * 15) / (W_max + 1)) : 15;
        if (bkt < 0) bkt = 0;
        if (bkt > 15) bkt = 15;
        loc[bkt] += 1u;
    }

    #pragma unroll
    for (int k = 0; k < 16; ++k) s_cnt[k][tid] = loc[k];
    __syncthreads();

    __shared__ uint32_t s_bkt_tot[16];
    if (tid < 16) {
        uint32_t sum = 0u;
        for (int i = 0; i < 256; ++i) {
            uint32_t v = s_cnt[tid][i];
            s_cnt[tid][i] = sum;
            sum += v;
        }
        s_bkt_tot[tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t base = 0u;
        for (int k = 0; k < 16; ++k) {
            uint32_t v = s_bkt_tot[k];
            s_bkt_tot[k] = base;
            base += v;
        }
    }
    __syncthreads();

    uint32_t off[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) off[k] = s_bkt_tot[k] + s_cnt[k][tid];

    for (uint32_t t = t_beg; t < t_end; ++t) {
        uint32_t qb64 = t % n_qb64;
        uint32_t b = t / n_qb64;
        int32_t W_raw = block_count[b * sbc_b + static_cast<int64_t>(qb64) * sbc_qb];
        int32_t W = (W_raw < W_max) ? W_raw : W_max;
        if (W < 0) W = 0;
        int32_t bkt = (W_max > 0) ? (15 - (W * 15) / (W_max + 1)) : 15;
        if (bkt < 0) bkt = 0;
        if (bkt > 15) bkt = 15;
        g_gqa4_v8_sorted_qb64[off[bkt]++] = t;
    }
}

template <int M_ROWS>
static __device__ __forceinline__ void run_4w16k_v8_body(
    const SparseGqa4Params& p, int32_t b_i32, int32_t qb32_i32, int32_t qb64_i32,
    int tid, int wave, int lane, int row16, int g, uint16_t smem[4 * 2048]
) {
    const int64_t b = static_cast<int64_t>(b_i32);
    const int64_t qb64 = static_cast<int64_t>(qb64_i32);
    int32_t W_raw = s1_scalar_load_i32(p.block_count + b * p.sbc_b + qb64 * p.sbc_qb);
    const int32_t W = (W_raw < p.W_max) ? W_raw : p.W_max;
    const int q_tok_base = qb32_i32 * 32;

    if (W <= 0) [[unlikely]] {
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            int q_tok = q_tok_base + m * 16 + row16;
            if (q_tok < p.Lq) {
                uint16_t* o_ptr = p.O + b * p.so_b + static_cast<int64_t>(q_tok) * p.so_l + static_cast<int64_t>(wave) * p.so_h + g * 8;
                *reinterpret_cast<uint4*>(o_ptr) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(o_ptr + 32) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(o_ptr + 64) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(o_ptr + 96) = make_uint4(0, 0, 0, 0);
                if (g == 0) {
                    p.LSE[b * p.slse_b + static_cast<int64_t>(wave) * p.slse_h + static_cast<int64_t>(q_tok) * p.slse_l] = INFINITY;
                }
            }
        }
        return;
    }

    uint4 q_reg[M_ROWS][4];
    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        int q_tok = q_tok_base + m * 16 + row16;
        const uint16_t* q_ptr = p.Q + b * p.sq_b + static_cast<int64_t>(q_tok) * p.sq_l + static_cast<int64_t>(wave) * p.sq_h;
        bool valid_q = (q_tok < p.Lq);
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            q_reg[m][kp] = valid_q ? *reinterpret_cast<const uint4*>(q_ptr + kp * 32 + g * 8) : make_uint4(0, 0, 0, 0);
        }
    }

    s1_floatx4 o_acc[M_ROWS][8];
    float m_state[M_ROWS], l_state[M_ROWS];
    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        m_state[m] = -1e20f;
        l_state[m] = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) o_acc[m][dt] = {0.f, 0.f, 0.f, 0.f};
    }

    const int dma_r16 = lane >> 2;
    const int dma_c4_phys = lane & 3;
    const int dma_c4_log = dma_c4_phys ^ ((dma_r16 >> 1) & 3);
    const int dma_r16_perm = ((dma_r16 & 3) << 2) | (dma_r16 >> 2);
    const int32_t sk_l_i32 = p.sk_l;
    const int32_t sv_l_i32 = p.sv_l;
    const int32_t k_base_voff = static_cast<int32_t>((static_cast<int64_t>(wave * 16 + dma_r16_perm) * sk_l_i32 + dma_c4_log * 8) * 2);
    const int32_t v_base_voff = static_cast<int32_t>((static_cast<int64_t>(dma_r16) * sv_l_i32 + wave * 32 + dma_c4_phys * 8) * 2);

    const int32_t* bo_ptr = p.block_offset + b * p.sbo_b + qb64 * p.sbo_qb;
    const uint16_t* K_b = p.K + b * p.sk_b;
    const uint16_t* V_b = p.V + b * p.sv_b;

    const int c4_phys = g ^ ((row16 >> 1) & 3);
    const uint32_t wave_lds_m0 = __builtin_amdgcn_readfirstlane(
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem + wave * 512)));
    const int32_t v_row_step_bytes = __builtin_amdgcn_readfirstlane(16 * sv_l_i32 * 2);

    const __attribute__((address_space(3))) s1_uintx4* sK0_lds =
        (const __attribute__((address_space(3))) s1_uintx4*)(smem + row16 * 32 + c4_phys * 8);
    uint16_t* sV0_lane_ptr = smem + lane * 8;

    using SPStorage = SplitSP<M_ROWS>;

    auto k_slice_slot = [&]<int SLOT, int KP>(SPStorage& sp) {
        const __attribute__((address_space(3))) s1_uintx4* base = sK0_lds + SLOT * 256;
        __builtin_amdgcn_sched_barrier(0); __builtin_amdgcn_s_setprio(0); __builtin_amdgcn_sched_barrier(0);
        s1_uintx4 kb0 = base[0 * 64];
        s1_uintx4 kb1 = base[1 * 64];
        s1_uintx4 kb2 = base[2 * 64];
        s1_uintx4 kb3 = base[3 * 64];
        __builtin_amdgcn_sched_barrier(0); __builtin_amdgcn_s_setprio(1); __builtin_amdgcn_sched_barrier(0);
        s1_uintx4 kb[4] = {kb0, kb1, kb2, kb3};
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const s1_shortx4* k_pair = reinterpret_cast<const s1_shortx4*>(&kb[nt]);
            #pragma unroll
            for (int m = 0; m < M_ROWS; ++m) {
                const s1_shortx4* q_pair = reinterpret_cast<const s1_shortx4*>(&q_reg[m][KP]);
                sp.f[m][nt] = s1_mmac_bf16_16x16x16(q_pair[0], k_pair[0], sp.f[m][nt]);
                sp.f[m][nt] = s1_mmac_bf16_16x16x16(q_pair[1], k_pair[1], sp.f[m][nt]);
            }
        }
        __builtin_amdgcn_sched_barrier(0); __builtin_amdgcn_s_setprio(0); __builtin_amdgcn_sched_barrier(0);
    };

    auto v_slice_slot = [&]<int SLOT, int NT>(SPStorage& sp) {
        uint16_t* base = sV0_lane_ptr + SLOT * 2048;
        __builtin_amdgcn_sched_barrier(0); __builtin_amdgcn_s_setprio(0); __builtin_amdgcn_sched_barrier(0);
        s1_shortx8 vb0 = s1_read_m32x16_lds<0 * 1024>(base);
        s1_shortx8 vb1 = s1_read_m32x16_lds<1 * 1024>(base);
        s1_shortx8 vb2 = s1_read_m32x16_lds<2 * 1024>(base);
        s1_shortx8 vb3 = s1_read_m32x16_lds<3 * 1024>(base);
        __builtin_amdgcn_sched_barrier(0); __builtin_amdgcn_s_setprio(1); __builtin_amdgcn_sched_barrier(0);
        s1_shortx8 vb[4] = {vb0, vb1, vb2, vb3};
        #pragma unroll
        for (int d32 = 0; d32 < 4; ++d32) {
            const s1_shortx4* vp = reinterpret_cast<const s1_shortx4*>(&vb[d32]);
            #pragma unroll
            for (int m = 0; m < M_ROWS; ++m) {
                o_acc[m][d32 * 2 + 0] = s1_mmac_bf16_16x16x16(sp.h[m][NT], vp[0], o_acc[m][d32 * 2 + 0]);
                o_acc[m][d32 * 2 + 1] = s1_mmac_bf16_16x16x16(sp.h[m][NT], vp[1], o_acc[m][d32 * 2 + 1]);
            }
        }
        __builtin_amdgcn_sched_barrier(0); __builtin_amdgcn_s_setprio(0); __builtin_amdgcn_sched_barrier(0);
    };

    auto softmax_convert_inplace = [&](SPStorage& sp, const int32_t* next_bo_ptr, bool skip_rescale, bool is_last) {
        float m_cur[M_ROWS];
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            float mc = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s1_floatx2* s2 = reinterpret_cast<s1_floatx2*>(&sp.f[m][nt]);
                mc = fmaxf(mc, fmaxf(fmaxf(s2[0][0], s2[0][1]), fmaxf(s2[1][0], s2[1][1])));
            }
            mc = fmaxf(mc, __shfl_xor(mc, 16, 64));
            mc = fmaxf(mc, __shfl_xor(mc, 32, 64));
            m_cur[m] = mc;
        }
        float m_new_arr[M_ROWS], p_scale_arr[M_ROWS];
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            float mn = fmaxf(m_state[m], m_cur[m]);
            m_new_arr[m] = mn;
            p_scale_arr[m] = skip_rescale ? 0.0f : s1_exp2f((m_state[m] - mn) * p.scale_log2e);
            m_state[m] = mn;
        }
        int32_t tok_n_raw = next_bo_ptr ? s1_scalar_prefetch_i32(next_bo_ptr) : 0;

        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            float p_scale = p_scale_arr[m];
            float neg_m_scale = -(m_new_arr[m] * p.scale_log2e);
            if (!skip_rescale) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    s1_floatx2* o2 = reinterpret_cast<s1_floatx2*>(&o_acc[m][dt]);
                    o2[0] = o2[0] * p_scale;
                    o2[1] = o2[1] * p_scale;
                }
            }
            const bool do_sgb = !skip_rescale && !is_last;
            float lo = skip_rescale ? 0.0f : (l_state[m] * p_scale);
            float hi = 0.f;
            s1_floatx4 ev0, ev1;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s1_floatx4 arg, ev;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    arg[i] = fmaf(sp.f[m][nt][i], p.scale_log2e, neg_m_scale);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ev[i] = s1_exp2f(arg[i]);
                    if (do_sgb) {
                        __builtin_amdgcn_sched_group_barrier(0x0002, 2, 0);
                    }
                }
                sp.h[m][nt] = s1_cvt_p_tile_fast_rne(ev);
                if (nt == 0) ev0 = ev;
                else if (nt == 1) ev1 = ev;
                else if (nt == 2) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) lo += ev[i] + ev0[i];
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) hi += ev[i] + ev1[i];
                }
            }
            l_state[m] = lo + hi;
        }
        return tok_n_raw;
    };

    auto step_k_v0 = [&](s1_vec4_uint& kr, s1_vec4_uint& vr, int32_t w, SPStorage& sp, bool is_last, bool skip_rescale, s1_vec4_uint& vr_n) {
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                sp.f[m][nt] = {0.f, 0.f, 0.f, 0.f};

        s1_dma_lds_asm(wave_lds_m0 + 3 * 4096, kr, k_base_voff, 3 * 64);
        s1_wait_vmcnt<3>(); s1_cta_barrier(); k_slice_slot.template operator()<0, 0>(sp); s1_cta_barrier();
        s1_dma_lds_asm(wave_lds_m0 + 0 * 4096, vr, v_base_voff, 0 * v_row_step_bytes);
        s1_wait_vmcnt<3>(); s1_cta_barrier(); k_slice_slot.template operator()<1, 1>(sp); s1_cta_barrier();
        s1_dma_lds_asm(wave_lds_m0 + 1 * 4096, vr, v_base_voff, 1 * v_row_step_bytes);
        s1_wait_vmcnt<3>(); s1_cta_barrier(); k_slice_slot.template operator()<2, 2>(sp); s1_cta_barrier();
        s1_dma_lds_asm(wave_lds_m0 + 2 * 4096, vr, v_base_voff, 2 * v_row_step_bytes);
        s1_wait_vmcnt<3>(); s1_cta_barrier(); k_slice_slot.template operator()<3, 3>(sp); s1_cta_barrier();

        int32_t tok_n_raw = softmax_convert_inplace(sp, is_last ? nullptr : (bo_ptr + W - 2 - w), skip_rescale, is_last);

        s1_dma_lds_asm(wave_lds_m0 + 3 * 4096, vr, v_base_voff, 3 * v_row_step_bytes);
        if (is_last) {
            s1_wait_vmcnt<3>(); s1_cta_barrier(); v_slice_slot.template operator()<0, 0>(sp);
            s1_wait_vmcnt<2>(); s1_cta_barrier(); v_slice_slot.template operator()<1, 1>(sp);
            s1_wait_vmcnt<1>(); s1_cta_barrier(); v_slice_slot.template operator()<2, 2>(sp);
            s1_wait_vmcnt<0>(); s1_cta_barrier(); v_slice_slot.template operator()<3, 3>(sp);
            return;
        }

        s1_wait_vmcnt<3>(); s1_cta_barrier();
        int32_t tok_n = s1_scalar_wait_i32(tok_n_raw);
        kr = s1_make_rsrc(K_b + static_cast<int64_t>(tok_n) * sk_l_i32);
        vr_n = s1_make_rsrc(V_b + static_cast<int64_t>(tok_n) * sv_l_i32);
        v_slice_slot.template operator()<0, 0>(sp); s1_cta_barrier();
        s1_dma_lds_asm(wave_lds_m0 + 0 * 4096, kr, k_base_voff, 0 * 64);
        s1_wait_vmcnt<3>(); s1_cta_barrier(); v_slice_slot.template operator()<1, 1>(sp); s1_cta_barrier();
        s1_dma_lds_asm(wave_lds_m0 + 1 * 4096, kr, k_base_voff, 1 * 64);
        s1_wait_vmcnt<3>(); s1_cta_barrier(); v_slice_slot.template operator()<2, 2>(sp); s1_cta_barrier();
        s1_dma_lds_asm(wave_lds_m0 + 2 * 4096, kr, k_base_voff, 2 * 64);
        s1_wait_vmcnt<3>(); s1_cta_barrier(); v_slice_slot.template operator()<3, 3>(sp); s1_cta_barrier();
        vr = vr_n;
    };

    int32_t tok0_raw = s1_scalar_prefetch_i32(bo_ptr + W - 1);
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_s_waitcnt(0x0f70);
#endif
    int32_t tok0 = s1_scalar_wait_i32(tok0_raw);
    s1_vec4_uint kr = s1_make_rsrc(K_b + static_cast<int64_t>(tok0) * sk_l_i32);
    s1_vec4_uint vr = s1_make_rsrc(V_b + static_cast<int64_t>(tok0) * sv_l_i32);
    s1_dma_lds_asm(wave_lds_m0 + 0 * 4096, kr, k_base_voff, 0 * 64);
    s1_dma_lds_asm(wave_lds_m0 + 1 * 4096, kr, k_base_voff, 1 * 64);
    s1_dma_lds_asm(wave_lds_m0 + 2 * 4096, kr, k_base_voff, 2 * 64);

    if constexpr (M_ROWS == 2) {
        if (W > 1) {
            SPStorage sp;
            s1_vec4_uint vr_n;
            step_k_v0(kr, vr, 0, sp, false, true, vr_n);
            for (int32_t w = 1; w < W - 1; ++w) {
                step_k_v0(kr, vr, w, sp, false, false, vr_n);
            }
            step_k_v0(kr, vr, W - 1, sp, true, false, vr_n);
        } else {
            SPStorage sp;
            s1_vec4_uint vr_n;
            step_k_v0(kr, vr, 0, sp, true, true, vr_n);
        }
    } else {
        for (int32_t w = 0; w < W - 1; ++w) {
            SPStorage sp;
            s1_vec4_uint vr_n;
            step_k_v0(kr, vr, w, sp, false, false, vr_n);
        }
        SPStorage sp;
        s1_vec4_uint vr_n;
        step_k_v0(kr, vr, W - 1, sp, true, false, vr_n);
    }

    __builtin_amdgcn_sched_barrier(0);
    uint16_t* sOut = smem;
    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        __syncthreads();
        l_state[m] += __shfl_xor(l_state[m], 32, 64);
        l_state[m] += __shfl_xor(l_state[m], 16, 64);
        float inv_l = (l_state[m] > 0.0f) ? __builtin_amdgcn_rcpf(l_state[m]) : 0.0f;
        float lse_val = (l_state[m] > 0.0f) ? fmaf(m_state[m], p.softmax_scale, __builtin_amdgcn_logf(l_state[m]) * 0.6931471805599453f) : INFINITY;
        int q_tok_store = q_tok_base + m * 16 + row16;
        if (g == 0 && q_tok_store < p.Lq) {
            p.LSE[b * p.slse_b + static_cast<int64_t>(wave) * p.slse_h + static_cast<int64_t>(q_tok_store) * p.slse_l] = lse_val;
        }
        int row_lds = wave * 16 + row16;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sOut[row_lds * 128 + dt * 16 + g + i * 4] = s1_f32_to_bf16_half_up(o_acc[m][dt][i] * inv_l);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = tid + k * 256;
            int lr = idx >> 4;
            int lc = (idx & 15) * 8;
            int h_id = lr >> 4;
            int r_in_16 = lr & 15;
            int q_tok = q_tok_base + m * 16 + r_in_16;
            if (q_tok < p.Lq) {
                *reinterpret_cast<uint4*>(p.O + b * p.so_b + static_cast<int64_t>(q_tok) * p.so_l + static_cast<int64_t>(h_id) * p.so_h + lc) =
                    *reinterpret_cast<const uint4*>(&sOut[lr * 128 + lc]);
            }
        }
    }
}

template <bool USE_SORT>
__global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(192))) void sparse_gqa4_4w16k_v8_kernel(const SparseGqa4Params p) {
    __shared__ __align__(128) uint16_t smem[4 * 2048];
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int row16 = lane & 15;
    const int g = lane >> 4;

    const uint32_t idx = blockIdx.x;
    uint32_t tile;
    if constexpr (USE_SORT) {
        const uint32_t qb64_flat = __builtin_amdgcn_readfirstlane(g_gqa4_v8_sorted_qb64[idx >> 1]);
        tile = (qb64_flat << 1) | (idx & 1u);
    } else {
        tile = idx;
    }
    int32_t qb32 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(tile % p.n_tiles_x));
    int32_t b = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(tile / p.n_tiles_x));
    int32_t qb64 = qb32 >> 1;
    int q_tok_base = qb32 * 32;
    if (q_tok_base + 16 < p.Lq) {
        run_4w16k_v8_body<2>(p, b, qb32, qb64, tid, wave, lane, row16, g, smem);
    } else {
        run_4w16k_v8_body<1>(p, b, qb32, qb64, tid, wave, lane, row16, g, smem);
    }
}

void forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor block_count,
    torch::Tensor block_offset,
    torch::Tensor out,
    torch::Tensor lse,
    double softmax_scale
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda() && lse.is_cuda()
                && block_count.is_cuda() && block_offset.is_cuda(), "all tensors must be CUDA");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16
                && v.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "Q/K/V/Out must be bfloat16");
    TORCH_CHECK(lse.scalar_type() == at::kFloat, "lse must be float32");
    TORCH_CHECK(block_count.scalar_type() == at::kInt && block_offset.scalar_type() == at::kInt,
                "block_count and block_offset must be int32");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4 && lse.dim() == 3,
                "unexpected tensor ranks");

    const int64_t B = q.size(0);
    const int64_t Lq = q.size(1);
    TORCH_CHECK(q.size(2) == 4 && q.size(3) == 128, "q must have shape [B, Lq, 4, 128]");
    TORCH_CHECK(k.size(0) == B && k.size(2) == 1 && k.size(3) == 128, "k must have shape [B, Lk, 1, 128]");
    TORCH_CHECK(v.sizes() == k.sizes(), "v shape must match k");
    TORCH_CHECK(out.sizes() == q.sizes(), "out shape must match q");
    TORCH_CHECK(lse.size(0) == B && lse.size(1) == 4 && lse.size(2) >= Lq, "lse shape mismatch");

    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 && out.stride(3) == 1,
                "head dim must be contiguous");
    TORCH_CHECK((B == 1 || q.stride(0) % 8 == 0) && (Lq == 1 || q.stride(1) % 8 == 0) && (q.stride(2) % 8 == 0), "q strides unaligned");
    TORCH_CHECK((B == 1 || k.stride(0) % 8 == 0) && (k.size(1) == 1 || k.stride(1) % 8 == 0), "k strides unaligned");
    TORCH_CHECK((B == 1 || v.stride(0) % 8 == 0) && (v.size(1) == 1 || v.stride(1) % 8 == 0), "v strides unaligned");
    TORCH_CHECK((B == 1 || out.stride(0) % 8 == 0) && (Lq == 1 || out.stride(1) % 8 == 0) && (out.stride(2) % 8 == 0), "out strides unaligned");

    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.device() == out.device()
                && q.device() == lse.device() && q.device() == block_count.device()
                && q.device() == block_offset.device(), "all shared-page tensors must be on one device");
    hipDeviceProp_t properties;
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, q.get_device()));
    const std::string arch(properties.gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx936", "shared-page GQA4 requires gfx936");
    TORCH_CHECK(B <= 65535 && Lq <= INT32_MAX && block_offset.size(-1) <= INT32_MAX,
                "shared-page launch dimensions exceed supported range");

    if (B == 0 || Lq == 0) return;

    const int64_t n_qb = (Lq + 63) / 64;
    int64_t sbc_b = 0, sbc_qb = 0;
    if (block_count.dim() == 1) {
        TORCH_CHECK(block_count.size(0) == B, "block_count [B] mismatch");
        sbc_b = block_count.stride(0);
    } else if (block_count.dim() == 2) {
        TORCH_CHECK(block_count.size(0) == B && (block_count.size(1) == 1 || block_count.size(1) >= n_qb),
                    "block_count [B, n_qb] mismatch");
        sbc_b = block_count.stride(0);
        sbc_qb = (block_count.size(1) > 1) ? block_count.stride(1) : 0;
    } else if (block_count.dim() == 3) {
        TORCH_CHECK(block_count.size(0) == B
                    && (block_count.size(1) == 1 || block_count.stride(1) == 0)
                    && (block_count.size(2) == 1 || block_count.size(2) >= n_qb),
                    "block_count [B, Hbc, n_qb] must be shared across GQA heads");
        sbc_b = block_count.stride(0);
        sbc_qb = (block_count.size(2) > 1) ? block_count.stride(2) : 0;
    } else {
        TORCH_CHECK(false, "block_count must be 1D, 2D, or 3D");
    }

    int64_t sbo_b = 0, sbo_qb = 0;
    if (block_offset.dim() == 2) {
        TORCH_CHECK(block_offset.size(0) == B && block_offset.stride(1) == 1, "block_offset [B, W] mismatch");
        sbo_b = block_offset.stride(0);
    } else if (block_offset.dim() == 3) {
        TORCH_CHECK(block_offset.size(0) == B
                    && (block_offset.size(1) == 1 || block_offset.size(1) >= n_qb)
                    && block_offset.stride(2) == 1,
                    "block_offset [B, n_qb, W] mismatch");
        sbo_b = block_offset.stride(0);
        sbo_qb = (block_offset.size(1) > 1) ? block_offset.stride(1) : 0;
    } else if (block_offset.dim() == 4) {
        TORCH_CHECK(block_offset.size(0) == B
                    && (block_offset.size(1) == 1 || block_offset.stride(1) == 0)
                    && (block_offset.size(2) == 1 || block_offset.size(2) >= n_qb)
                    && block_offset.stride(3) == 1,
                    "block_offset [B, Hbo, n_qb, W] must be shared across GQA heads");
        sbo_b = block_offset.stride(0);
        sbo_qb = (block_offset.size(2) > 1) ? block_offset.stride(2) : 0;
    } else {
        TORCH_CHECK(false, "block_offset must be 2D, 3D, or 4D");
    }

    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(q.data_ptr())
        | reinterpret_cast<uintptr_t>(k.data_ptr())
        | reinterpret_cast<uintptr_t>(v.data_ptr())
        | reinterpret_cast<uintptr_t>(out.data_ptr());
    TORCH_CHECK((ptr_bits & 15u) == 0, "Q/K/V/Out pointers must be 16B aligned");

    const uint32_t n_qb32 = static_cast<uint32_t>((Lq + 31) / 32);
    const uint32_t n_qb64 = static_cast<uint32_t>(n_qb);
    const uint32_t total_tiles = n_qb32 * static_cast<uint32_t>(B);
    const uint64_t total_qb64_64 = static_cast<uint64_t>(n_qb64) * static_cast<uint64_t>(B);

    SparseGqa4Params p;
    p.Q = reinterpret_cast<const uint16_t*>(q.data_ptr());
    p.K = reinterpret_cast<const uint16_t*>(k.data_ptr());
    p.V = reinterpret_cast<const uint16_t*>(v.data_ptr());
    p.O = reinterpret_cast<uint16_t*>(out.data_ptr());
    p.LSE = lse.data_ptr<float>();
    p.block_count = block_count.data_ptr<int32_t>();
    p.block_offset = block_offset.data_ptr<int32_t>();
    p.B = static_cast<int32_t>(B);
    p.Lq = static_cast<int32_t>(Lq);
    p.W_max = static_cast<int32_t>(block_offset.size(-1));
    p.n_tiles_x = n_qb32;
    p.sq_b = q.stride(0);
    p.sq_l = q.stride(1);
    p.sq_h = static_cast<int32_t>(q.stride(2));
    p.sk_b = k.stride(0);
    p.sk_l = static_cast<int32_t>(k.stride(1));
    p.sv_b = v.stride(0);
    p.sv_l = static_cast<int32_t>(v.stride(1));
    p.so_b = out.stride(0);
    p.so_l = out.stride(1);
    p.so_h = static_cast<int32_t>(out.stride(2));
    p.slse_b = lse.stride(0);
    p.slse_h = static_cast<int32_t>(lse.stride(1));
    p.slse_l = static_cast<int32_t>(lse.stride(2));
    p.sbc_b = sbc_b;
    p.sbc_qb = static_cast<int32_t>(sbc_qb);
    p.sbo_b = sbo_b;
    p.sbo_qb = static_cast<int32_t>(sbo_qb);
    p.softmax_scale = static_cast<float>(softmax_scale);
    p.scale_log2e = static_cast<float>(softmax_scale * 1.4426950408889634);

    c10::OptionalDeviceGuard guard(q.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    if ((n_qb32 % 2u == 0u) && total_qb64_64 <= static_cast<uint64_t>(kGqa4V8MaxSortQb64)) {
        sort_qb64_w_desc_v8_kernel<<<1, 256, 0, stream>>>(
            p.block_count, p.sbc_b, p.sbc_qb, p.W_max, n_qb64, static_cast<uint32_t>(total_qb64_64));
        C10_HIP_CHECK(hipGetLastError());
        sparse_gqa4_4w16k_v8_kernel<true><<<dim3(total_tiles, 1u, 1u), dim3(256), 0, stream>>>(p);
        C10_HIP_CHECK(hipGetLastError());
    } else {
        sparse_gqa4_4w16k_v8_kernel<false><<<dim3(total_tiles, 1u, 1u), dim3(256), 0, stream>>>(p);
        C10_HIP_CHECK(hipGetLastError());
    }
}

} // namespace flash_shared_page

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &flash_shared_page::forward);
}
