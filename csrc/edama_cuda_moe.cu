// src/edama_studio/csrc/edama_cuda_moe.cu
// Native zero-sync CUDA kernel suite v300 for Edama Studio 31B-A3B (Nemotron-H + Looped LoRA + Engram):
// 1. Chunked zero-sync INT4 / W4A8 / Ternary Q2_0 MoE for arbitrary T (decode, speculative verify, & full prefill)
// 2. Fused RMSNorm, Group-Gated RMSNorm, Dual Error-Feedback RMSNorm, MoE Recurrent Epilogue, & ReLU^2
// 3. Single-warp register-resident RankRecurrentCell (Looped LoRA r=32 & general r<=128, 1..4 steps)
// 4. Fused Top-K Sigmoid Router (GEMV + warp Top-K + normalize, emitting int32 indices directly)
// 5. Fused Mamba2 CausalConv1d + Selective State Update + Gated RMSNorm (T=1..16, static-address CUDA Graph safe)
// 6. Fused Static-KV Online-Softmax GQA Flash-Decode & Multi-Token Verify (T=1..16, static-address CUDA Graph safe)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cfloat>

#if defined(_WIN32)
#define EDAMA_CUDA_API __declspec(dllexport)
#else
#define EDAMA_CUDA_API __attribute__((visibility("default")))
#endif

namespace {

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}

__device__ __forceinline__ float round_bf16_f32(float v) {
    return bf16_u16_to_f32(f32_to_bf16_u16(v));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// dtype_code: 0 = bfloat16, 1 = float16, 2 = float32
__device__ __forceinline__ float load_elem_f32(const void* ptr, size_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return bf16_u16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    }
    if (dtype_code == 1) {
        return __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx));
    }
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ void store_elem_from_f32(void* ptr, size_t idx, float v, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_u16(v);
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(v);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = v;
    }
}

__device__ __forceinline__ float apply_act_dev(float u, int is_relu2) {
    if (is_relu2) {
        return (u > 0.0f) ? (u * u) : 0.0f;
    }
    return silu_f32(u);
}

__device__ __forceinline__ int32_t load_expert_idx(const void* top_k_idx, int s, int idx_is_i64) {
    if (idx_is_i64) {
        return static_cast<int32_t>(__ldg(reinterpret_cast<const int64_t*>(top_k_idx) + s));
    }
    return __ldg(reinterpret_cast<const int32_t*>(top_k_idx) + s);
}

__device__ __forceinline__ void quantize_a8_smem(float* sx, float* s_red, int dim, int tid) {
    float local_max = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        local_max = fmaxf(local_max, fabsf(sx[i]));
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            float sx_scale = __fdiv_rn(v, 127.0f);
            if (sx_scale < 1e-12f) sx_scale = 1e-12f;
            s_red[0] = sx_scale;
        }
    }
    __syncthreads();
    const float sx_scale = s_red[0];
    for (int i = tid; i < dim; i += 256) {
        float q = nearbyintf(__fdiv_rn(sx[i], sx_scale));
        q = fminf(127.0f, fmaxf(-127.0f, q));
        sx[i] = q * sx_scale;
    }
    __syncthreads();
}

__device__ __forceinline__ float dot8_int4(uint32_t packed4, float4 x0, float4 x1) {
    const float q0 = static_cast<float>(static_cast<int>(packed4 & 0x0Fu) - 8);
    const float q1 = static_cast<float>(static_cast<int>((packed4 >> 4) & 0x0Fu) - 8);
    const float q2 = static_cast<float>(static_cast<int>((packed4 >> 8) & 0x0Fu) - 8);
    const float q3 = static_cast<float>(static_cast<int>((packed4 >> 12) & 0x0Fu) - 8);
    const float q4 = static_cast<float>(static_cast<int>((packed4 >> 16) & 0x0Fu) - 8);
    const float q5 = static_cast<float>(static_cast<int>((packed4 >> 20) & 0x0Fu) - 8);
    const float q6 = static_cast<float>(static_cast<int>((packed4 >> 24) & 0x0Fu) - 8);
    const float q7 = static_cast<float>(static_cast<int>((packed4 >> 28) & 0x0Fu) - 8);
    float gdot = fmaf(q0, x0.x, fmaf(q1, x0.y, fmaf(q2, x0.z, q3 * x0.w)));
    return fmaf(q4, x1.x, fmaf(q5, x1.y, fmaf(q6, x1.z, fmaf(q7, x1.w, gdot))));
}

__device__ __forceinline__ void warp_dot_int4_g64_4rows(
    const uint8_t* p_base,
    size_t w_stride,
    const uint16_t* s_base,
    size_t s_stride,
    const float* sx,
    int in_dim,
    int n_valid,
    int lane,
    float& r0,
    float& r1,
    float& r2,
    float& r3
) {
    const int total_u32 = in_dim >> 3;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(p_base);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(p_base + (n_valid > 1 ? w_stride : 0));
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(p_base + (n_valid > 2 ? 2 * w_stride : 0));
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(p_base + (n_valid > 3 ? 3 * w_stride : 0));
    const uint16_t* s0 = s_base;
    const uint16_t* s1 = s_base + (n_valid > 1 ? s_stride : 0);
    const uint16_t* s2 = s_base + (n_valid > 2 ? 2 * s_stride : 0);
    const uint16_t* s3 = s_base + (n_valid > 3 ? 3 * s_stride : 0);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (n_valid == 4) {
        for (int w_idx = lane; w_idx < total_u32; w_idx += 32) {
            const int col = w_idx << 3;
            const int g_idx = w_idx >> 3;
            const float4 x0 = *reinterpret_cast<const float4*>(sx + col);
            const float4 x1 = *reinterpret_cast<const float4*>(sx + col + 4);
            const uint32_t pk0 = __ldg(p0 + w_idx);
            const uint32_t pk1 = __ldg(p1 + w_idx);
            const uint32_t pk2 = __ldg(p2 + w_idx);
            const uint32_t pk3 = __ldg(p3 + w_idx);
            const float sc0 = bf16_u16_to_f32(__ldg(s0 + g_idx));
            const float sc1 = bf16_u16_to_f32(__ldg(s1 + g_idx));
            const float sc2 = bf16_u16_to_f32(__ldg(s2 + g_idx));
            const float sc3 = bf16_u16_to_f32(__ldg(s3 + g_idx));
            a0 = fmaf(dot8_int4(pk0, x0, x1), sc0, a0);
            a1 = fmaf(dot8_int4(pk1, x0, x1), sc1, a1);
            a2 = fmaf(dot8_int4(pk2, x0, x1), sc2, a2);
            a3 = fmaf(dot8_int4(pk3, x0, x1), sc3, a3);
        }
    } else {
        for (int w_idx = lane; w_idx < total_u32; w_idx += 32) {
            const int col = w_idx << 3;
            const int g_idx = w_idx >> 3;
            const float4 x0 = *reinterpret_cast<const float4*>(sx + col);
            const float4 x1 = *reinterpret_cast<const float4*>(sx + col + 4);
            a0 = fmaf(dot8_int4(__ldg(p0 + w_idx), x0, x1), bf16_u16_to_f32(__ldg(s0 + g_idx)), a0);
            if (n_valid > 1) a1 = fmaf(dot8_int4(__ldg(p1 + w_idx), x0, x1), bf16_u16_to_f32(__ldg(s1 + g_idx)), a1);
            if (n_valid > 2) a2 = fmaf(dot8_int4(__ldg(p2 + w_idx), x0, x1), bf16_u16_to_f32(__ldg(s2 + g_idx)), a2);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    r0 = a0; r1 = a1; r2 = a2; r3 = a3;
}

__device__ __forceinline__ float dot16_q2(uint32_t packed4, float4 x0, float4 x1, float4 x2, float4 x3) {
    float gdot = 0.0f;
    const float4 xs[4] = {x0, x1, x2, x3};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bv = (packed4 >> (j * 8)) & 0xFFu;
        const float4 xv = xs[j];
        const float c0 = static_cast<float>(static_cast<int>(bv & 0x03u) - 1);
        const float c1 = static_cast<float>(static_cast<int>((bv >> 2) & 0x03u) - 1);
        const float c2 = static_cast<float>(static_cast<int>((bv >> 4) & 0x03u) - 1);
        const float c3 = static_cast<float>(static_cast<int>((bv >> 6) & 0x03u) - 1);
        gdot = fmaf(c0, xv.x, fmaf(c1, xv.y, fmaf(c2, xv.z, fmaf(c3, xv.w, gdot))));
    }
    return gdot;
}

__device__ __forceinline__ void warp_dot_ternary_q2_g64_4rows(
    const uint8_t* q_base,
    size_t w_stride,
    const uint16_t* s_base,
    size_t s_stride,
    const float* sx,
    int in_dim,
    int n_valid,
    int lane,
    float& r0,
    float& r1,
    float& r2,
    float& r3
) {
    const int total_u32 = in_dim >> 4;
    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q_base);
    const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q_base + (n_valid > 1 ? w_stride : 0));
    const uint32_t* q2 = reinterpret_cast<const uint32_t*>(q_base + (n_valid > 2 ? 2 * w_stride : 0));
    const uint32_t* q3 = reinterpret_cast<const uint32_t*>(q_base + (n_valid > 3 ? 3 * w_stride : 0));
    const __half* s0 = reinterpret_cast<const __half*>(s_base);
    const __half* s1 = reinterpret_cast<const __half*>(s_base + (n_valid > 1 ? s_stride : 0));
    const __half* s2 = reinterpret_cast<const __half*>(s_base + (n_valid > 2 ? 2 * s_stride : 0));
    const __half* s3 = reinterpret_cast<const __half*>(s_base + (n_valid > 3 ? 3 * s_stride : 0));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int w_idx = lane; w_idx < total_u32; w_idx += 32) {
        const int col = w_idx << 4;
        const int g_idx = w_idx >> 2;
        const float4 x0 = *reinterpret_cast<const float4*>(sx + col);
        const float4 x1 = *reinterpret_cast<const float4*>(sx + col + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(sx + col + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(sx + col + 12);
        a0 = fmaf(dot16_q2(__ldg(q0 + w_idx), x0, x1, x2, x3), __half2float(__ldg(s0 + g_idx)), a0);
        if (n_valid > 1) a1 = fmaf(dot16_q2(__ldg(q1 + w_idx), x0, x1, x2, x3), __half2float(__ldg(s1 + g_idx)), a1);
        if (n_valid > 2) a2 = fmaf(dot16_q2(__ldg(q2 + w_idx), x0, x1, x2, x3), __half2float(__ldg(s2 + g_idx)), a2);
        if (n_valid > 3) a3 = fmaf(dot16_q2(__ldg(q3 + w_idx), x0, x1, x2, x3), __half2float(__ldg(s3 + g_idx)), a3);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    r0 = a0; r1 = a1; r2 = a2; r3 = a3;
}

template <bool IS_TERNARY>
__device__ __forceinline__ void impl_moe_up_act(
    const void* __restrict__ x,
    const void* __restrict__ top_k_idx,
    const uint8_t* __restrict__ up_w,
    const uint16_t* __restrict__ up_s,
    float* __restrict__ hidden_out,
    int K,
    int M,
    int E,
    int top_k,
    int x_dtype,
    int idx_is_i64,
    int is_relu2,
    int is_w4a8
) {
    extern __shared__ float smem[];
    float* sx = smem;
    float* s_red = smem + K;

    const int s = static_cast<int>(blockIdx.y);
    const int32_t e = load_expert_idx(top_k_idx, s, idx_is_i64);
    if (e < 0 || e >= E) return;

    const int tok = s / top_k;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t x_base = static_cast<size_t>(tok) * static_cast<size_t>(K);
    for (int i = tid; i < K; i += 256) {
        sx[i] = load_elem_f32(x, x_base + static_cast<size_t>(i), x_dtype);
    }
    __syncthreads();

    if (!IS_TERNARY && is_w4a8) {
        quantize_a8_smem(sx, s_red, K, tid);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 4;
    if (row0 >= M) return;
    const int n_valid = (row0 + 4 <= M) ? 4 : (M - row0);

    const size_t exp_row = static_cast<size_t>(e) * static_cast<size_t>(M) + static_cast<size_t>(row0);
    const size_t w_stride = IS_TERNARY ? static_cast<size_t>(K >> 2) : static_cast<size_t>(K >> 1);
    const size_t s_stride = static_cast<size_t>(K >> 6);

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if constexpr (IS_TERNARY) {
        warp_dot_ternary_q2_g64_4rows(
            up_w + exp_row * w_stride, w_stride,
            up_s + exp_row * s_stride, s_stride,
            sx, K, n_valid, lane, u0, u1, u2, u3);
    } else {
        warp_dot_int4_g64_4rows(
            up_w + exp_row * w_stride, w_stride,
            up_s + exp_row * s_stride, s_stride,
            sx, K, n_valid, lane, u0, u1, u2, u3);
    }
    if (lane == 0) {
        float* h_dst = hidden_out + static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(row0);
        h_dst[0] = apply_act_dev(u0, is_relu2);
        if (n_valid > 1) h_dst[1] = apply_act_dev(u1, is_relu2);
        if (n_valid > 2) h_dst[2] = apply_act_dev(u2, is_relu2);
        if (n_valid > 3) h_dst[3] = apply_act_dev(u3, is_relu2);
    }
}

template <bool IS_TERNARY>
__device__ __forceinline__ void impl_moe_down_accum(
    const float* __restrict__ hidden_in,
    const void* __restrict__ top_k_idx,
    const void* __restrict__ top_k_w,
    const uint8_t* __restrict__ down_w,
    const uint16_t* __restrict__ down_s,
    float* __restrict__ out_f32,
    int K,
    int M,
    int E,
    int top_k,
    int idx_is_i64,
    int w_dtype,
    int is_w4a8
) {
    extern __shared__ float smem[];
    float* sh = smem;
    float* s_red = smem + M;

    const int s = static_cast<int>(blockIdx.y);
    const int32_t e = load_expert_idx(top_k_idx, s, idx_is_i64);
    if (e < 0 || e >= E) return;

    const float weight_s = load_elem_f32(top_k_w, static_cast<size_t>(s), w_dtype);
    if (weight_s == 0.0f) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float* h_src = hidden_in + static_cast<size_t>(s) * static_cast<size_t>(M);
    for (int i = tid; i < M; i += 256) {
        sh[i] = h_src[i];
    }
    __syncthreads();

    if (!IS_TERNARY && is_w4a8) {
        quantize_a8_smem(sh, s_red, M, tid);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 4;
    if (row0 >= K) return;
    const int n_valid = (row0 + 4 <= K) ? 4 : (K - row0);

    const size_t exp_row = static_cast<size_t>(e) * static_cast<size_t>(K) + static_cast<size_t>(row0);
    const size_t w_stride = IS_TERNARY ? static_cast<size_t>(M >> 2) : static_cast<size_t>(M >> 1);
    const size_t s_stride = static_cast<size_t>(M >> 6);

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    if constexpr (IS_TERNARY) {
        warp_dot_ternary_q2_g64_4rows(
            down_w + exp_row * w_stride, w_stride,
            down_s + exp_row * s_stride, s_stride,
            sh, M, n_valid, lane, y0, y1, y2, y3);
    } else {
        warp_dot_int4_g64_4rows(
            down_w + exp_row * w_stride, w_stride,
            down_s + exp_row * s_stride, s_stride,
            sh, M, n_valid, lane, y0, y1, y2, y3);
    }
    if (lane == 0) {
        const int tok = s / top_k;
        float* o_dst = out_f32 + static_cast<size_t>(tok) * static_cast<size_t>(K) + static_cast<size_t>(row0);
        atomicAdd(&o_dst[0], y0 * weight_s);
        if (n_valid > 1) atomicAdd(&o_dst[1], y1 * weight_s);
        if (n_valid > 2) atomicAdd(&o_dst[2], y2 * weight_s);
        if (n_valid > 3) atomicAdd(&o_dst[3], y3 * weight_s);
    }
}

__host__ __device__ __forceinline__ size_t dtype_elem_bytes(int dt) {
    return (dt == 2) ? 4u : 2u;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* s_red, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wsum = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (lane == 0) s_red[0] = wsum;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float warp_step_rank32(
    float h,
    int lane,
    float eps,
    const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ pw
) {
    float sq = h * h;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 32.0f) + eps);
    const float normed_bf16 = round_bf16_f32(round_bf16_f32(h * inv_rms) * bf16_u16_to_f32(__ldg(nw + lane)));
    const float act = round_bf16_f32(silu_f32(normed_bf16));

    const uint16_t* prow = pw + lane * 32;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; k += 2) {
        const uint32_t w2 = __ldg(reinterpret_cast<const uint32_t*>(prow + k));
        const float wk0 = bf16_u16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
        const float wk1 = bf16_u16_to_f32(static_cast<uint16_t>(w2 >> 16));
        const float uk0 = __shfl_sync(0xffffffffu, act, k);
        const float uk1 = __shfl_sync(0xffffffffu, act, k + 1);
        acc = fmaf(wk0, uk0, acc);
        acc = fmaf(wk1, uk1, acc);
    }
    return round_bf16_f32(h + round_bf16_f32(acc));
}

} // namespace

extern "C" {

__global__ void __launch_bounds__(256) edama_k_moe_up_int4(
    const void* __restrict__ x,
    const void* __restrict__ top_k_idx,
    const uint8_t* __restrict__ up_w,
    const uint16_t* __restrict__ up_s,
    float* __restrict__ hidden_out,
    int K, int M, int E, int top_k,
    int x_dtype, int idx_is_i64, int is_relu2, int is_w4a8
) {
    impl_moe_up_act<false>(x, top_k_idx, up_w, up_s, hidden_out, K, M, E, top_k, x_dtype, idx_is_i64, is_relu2, is_w4a8);
}

__global__ void __launch_bounds__(256) edama_k_moe_dn_int4(
    const float* __restrict__ hidden_in,
    const void* __restrict__ top_k_idx,
    const void* __restrict__ top_k_w,
    const uint8_t* __restrict__ down_w,
    const uint16_t* __restrict__ down_s,
    float* __restrict__ out_f32,
    int K, int M, int E, int top_k,
    int idx_is_i64, int w_dtype, int is_w4a8
) {
    impl_moe_down_accum<false>(hidden_in, top_k_idx, top_k_w, down_w, down_s, out_f32, K, M, E, top_k, idx_is_i64, w_dtype, is_w4a8);
}

__global__ void __launch_bounds__(256) edama_k_moe_up_q2(
    const void* __restrict__ x,
    const void* __restrict__ top_k_idx,
    const uint8_t* __restrict__ up_w,
    const uint16_t* __restrict__ up_s,
    float* __restrict__ hidden_out,
    int K, int M, int E, int top_k,
    int x_dtype, int idx_is_i64, int is_relu2
) {
    impl_moe_up_act<true>(x, top_k_idx, up_w, up_s, hidden_out, K, M, E, top_k, x_dtype, idx_is_i64, is_relu2, 0);
}

__global__ void __launch_bounds__(256) edama_k_moe_dn_q2(
    const float* __restrict__ hidden_in,
    const void* __restrict__ top_k_idx,
    const void* __restrict__ top_k_w,
    const uint8_t* __restrict__ down_w,
    const uint16_t* __restrict__ down_s,
    float* __restrict__ out_f32,
    int K, int M, int E, int top_k,
    int idx_is_i64, int w_dtype
) {
    impl_moe_down_accum<true>(hidden_in, top_k_idx, top_k_w, down_w, down_s, out_f32, K, M, E, top_k, idx_is_i64, w_dtype, 0);
}

__global__ void __launch_bounds__(256) edama_k_cast_out(
    float* __restrict__ src_f32,
    void* __restrict__ dst,
    uint64_t n,
    int out_dtype,
    int zero_src
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        const float v = src_f32[idx];
        store_elem_from_f32(dst, static_cast<size_t>(idx), v, out_dtype);
        if (zero_src) {
            src_f32[idx] = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// Fused RMSNorm / Gated RMSNorm / Dual Error-Feedback Norm / Epilogue / ReLU^2
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(256) edama_k_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int32_t D,
    float eps
) {
    __shared__ float s_red[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    uint16_t* o_row = out + static_cast<size_t>(row) * static_cast<size_t>(D);

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = bf16_u16_to_f32(__ldg(x_row + i));
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float tot_sq = block_reduce_sum_256(sum_sq, s_red, tid);
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(D) + eps);

    for (int i = tid; i < D; i += 256) {
        const float v = bf16_u16_to_f32(__ldg(x_row + i));
        const float wi = bf16_u16_to_f32(__ldg(w + i));
        o_row[i] = f32_to_bf16_u16((v * inv_rms) * wi);
    }
}

__global__ void __launch_bounds__(128) edama_k_rmsnorm_gated_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate,
    int32_t gate_stride,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int32_t D,
    int32_t group_size,
    float eps
) {
    __shared__ float s_red[4];
    const int grp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int col0 = grp * group_size;

    const uint16_t* x_grp = x + static_cast<size_t>(row) * static_cast<size_t>(D) + col0;
    const uint16_t* g_grp = (gate != nullptr)
        ? (gate + static_cast<size_t>(row) * static_cast<size_t>(gate_stride) + col0)
        : nullptr;
    const uint16_t* w_grp = w + col0;
    uint16_t* o_grp = out + static_cast<size_t>(row) * static_cast<size_t>(D) + col0;

    float sum_sq = 0.0f;
    for (int i = tid; i < group_size; i += 128) {
        float v = bf16_u16_to_f32(__ldg(x_grp + i));
        if (g_grp != nullptr) {
            v *= silu_f32(bf16_u16_to_f32(__ldg(g_grp + i)));
        }
        sum_sq = fmaf(v, v, sum_sq);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0) s_red[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float ws = (lane < 4) ? s_red[lane] : 0.0f;
        ws += __shfl_xor_sync(0xffffffffu, ws, 2);
        ws += __shfl_xor_sync(0xffffffffu, ws, 1);
        if (lane == 0) s_red[0] = ws;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(group_size) + eps);

    for (int i = tid; i < group_size; i += 128) {
        float v = bf16_u16_to_f32(__ldg(x_grp + i));
        if (g_grp != nullptr) {
            v *= silu_f32(bf16_u16_to_f32(__ldg(g_grp + i)));
        }
        const float normed_bf16 = round_bf16_f32(v * inv_rms);
        const float wi = bf16_u16_to_f32(__ldg(w_grp + i));
        o_grp[i] = f32_to_bf16_u16(wi * normed_bf16);
    }
}

__global__ void __launch_bounds__(256) edama_k_moe_err_norm_mod_bf16(
    const uint16_t* __restrict__ h_cur,
    const uint16_t* __restrict__ h_0,
    const uint16_t* __restrict__ block_w,
    const uint16_t* __restrict__ err_w,
    const float* __restrict__ err_scale_ptr,
    uint16_t* __restrict__ out,
    int32_t D,
    float eps_block,
    float eps_err
) {
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(D);

    float sq_cur = 0.0f;
    float sq_err = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float hc = bf16_u16_to_f32(__ldg(h_cur + base + i));
        const float h0 = bf16_u16_to_f32(__ldg(h_0 + base + i));
        const float ei = round_bf16_f32(hc - h0);
        sq_cur = fmaf(hc, hc, sq_cur);
        sq_err = fmaf(ei, ei, sq_err);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_cur += __shfl_xor_sync(0xffffffffu, sq_cur, off);
        sq_err += __shfl_xor_sync(0xffffffffu, sq_err, off);
    }
    if (lane == 0) {
        s_red0[warp] = sq_cur;
        s_red1[warp] = sq_err;
    }
    __syncthreads();
    if (warp == 0) {
        float w0 = (lane < 8) ? s_red0[lane] : 0.0f;
        float w1 = (lane < 8) ? s_red1[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            w0 += __shfl_xor_sync(0xffffffffu, w0, off);
            w1 += __shfl_xor_sync(0xffffffffu, w1, off);
        }
        if (lane == 0) {
            s_red0[0] = rsqrtf(w0 / static_cast<float>(D) + eps_block);
            s_red1[0] = rsqrtf(w1 / static_cast<float>(D) + eps_err);
        }
    }
    __syncthreads();
    const float inv_rms_cur = s_red0[0];
    const float inv_rms_err = s_red1[0];
    const float escale = round_bf16_f32(__ldg(err_scale_ptr));

    for (int i = tid; i < D; i += 256) {
        const float hc = bf16_u16_to_f32(__ldg(h_cur + base + i));
        const float h0 = bf16_u16_to_f32(__ldg(h_0 + base + i));
        const float ei = round_bf16_f32(hc - h0);
        const float u = round_bf16_f32((hc * inv_rms_cur) * bf16_u16_to_f32(__ldg(block_w + i)));
        const float e = round_bf16_f32((ei * inv_rms_err) * bf16_u16_to_f32(__ldg(err_w + i)));
        out[base + i] = f32_to_bf16_u16(u + round_bf16_f32(escale * e));
    }
}

__global__ void __launch_bounds__(256) edama_k_moe_rec_epilogue_bf16(
    const uint16_t* __restrict__ h_cur,
    const uint16_t* __restrict__ shared_d,
    const uint16_t* __restrict__ assoc_d,
    const float* __restrict__ shared_gate_ptr,
    float scaling,
    uint16_t* __restrict__ out,
    int32_t total_elems
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= total_elems) return;
    float v = bf16_u16_to_f32(__ldg(h_cur + idx));
    if (shared_d != nullptr && shared_gate_ptr != nullptr) {
        const float g = round_bf16_f32(tanhf(__ldg(shared_gate_ptr)));
        v = round_bf16_f32(v + round_bf16_f32(g * bf16_u16_to_f32(__ldg(shared_d + idx))));
    }
    const float ad = round_bf16_f32(bf16_u16_to_f32(__ldg(assoc_d + idx)) * scaling);
    out[idx] = f32_to_bf16_u16(v + ad);
}

__global__ void __launch_bounds__(256) edama_k_relu2_bf16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ out,
    int32_t total_elems
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= total_elems) return;
    const float v = bf16_u16_to_f32(__ldg(x + idx));
    const float r = (v > 0.0f) ? (v * v) : 0.0f;
    out[idx] = f32_to_bf16_u16(r);
}

// -----------------------------------------------------------------------------
// Fused Single-Warp RankRecurrentCell (Looped LoRA r=32 & general r<=128)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(128) edama_k_rank_recurrent_r32_bf16(
    const uint16_t* __restrict__ z,
    uint16_t* __restrict__ out,
    int32_t N,
    int32_t n_steps,
    float eps,
    const uint16_t* __restrict__ nw0, const uint16_t* __restrict__ pw0,
    const uint16_t* __restrict__ nw1, const uint16_t* __restrict__ pw1,
    const uint16_t* __restrict__ nw2, const uint16_t* __restrict__ pw2,
    const uint16_t* __restrict__ nw3, const uint16_t* __restrict__ pw3
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    float h = bf16_u16_to_f32(__ldg(z + row * 32 + lane));
    if (n_steps >= 1 && nw0 && pw0) h = warp_step_rank32(h, lane, eps, nw0, pw0);
    if (n_steps >= 2 && nw1 && pw1) h = warp_step_rank32(h, lane, eps, nw1, pw1);
    if (n_steps >= 3 && nw2 && pw2) h = warp_step_rank32(h, lane, eps, nw2, pw2);
    if (n_steps >= 4 && nw3 && pw3) h = warp_step_rank32(h, lane, eps, nw3, pw3);
    out[row * 32 + lane] = f32_to_bf16_u16(h);
}

__global__ void __launch_bounds__(128) edama_k_rank_recurrent_gen_bf16(
    const uint16_t* __restrict__ z,
    uint16_t* __restrict__ out,
    int32_t R,
    int32_t n_steps,
    float eps,
    const uint16_t* __restrict__ nw0, const uint16_t* __restrict__ pw0,
    const uint16_t* __restrict__ nw1, const uint16_t* __restrict__ pw1,
    const uint16_t* __restrict__ nw2, const uint16_t* __restrict__ pw2,
    const uint16_t* __restrict__ nw3, const uint16_t* __restrict__ pw3
) {
    __shared__ float s_act[128];
    __shared__ float s_red[4];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* nws[4] = {nw0, nw1, nw2, nw3};
    const uint16_t* pws[4] = {pw0, pw1, pw2, pw3};

    float h = (tid < R) ? bf16_u16_to_f32(__ldg(z + row * R + tid)) : 0.0f;
    for (int s = 0; s < n_steps && s < 4; ++s) {
        if (!nws[s] || !pws[s]) break;
        float sq = (tid < R) ? (h * h) : 0.0f;
        const int warp = tid >> 5;
        const int lane = tid & 31;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float ws = (lane < 4) ? s_red[lane] : 0.0f;
            ws += __shfl_xor_sync(0xffffffffu, ws, 2);
            ws += __shfl_xor_sync(0xffffffffu, ws, 1);
            if (lane == 0) s_red[0] = rsqrtf(ws / static_cast<float>(R) + eps);
        }
        __syncthreads();
        if (tid < R) {
            const float u = round_bf16_f32(round_bf16_f32(h * s_red[0]) * bf16_u16_to_f32(__ldg(nws[s] + tid)));
            s_act[tid] = round_bf16_f32(silu_f32(u));
        }
        __syncthreads();
        if (tid < R) {
            const uint16_t* prow = pws[s] + tid * R;
            float acc = 0.0f;
            for (int k = 0; k < R; ++k) {
                acc = fmaf(bf16_u16_to_f32(__ldg(prow + k)), s_act[k], acc);
            }
            h = round_bf16_f32(h + round_bf16_f32(acc));
        }
        __syncthreads();
    }
    if (tid < R) {
        out[row * R + tid] = f32_to_bf16_u16(h);
    }
}

// -----------------------------------------------------------------------------
// Fused Top-K Sigmoid Router (GEMV + Single-Warp Top-K)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(256) edama_k_router_gemv_bf16(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ logits_out,
    int32_t K,
    int32_t E
) {
    extern __shared__ float sx[];
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const uint16_t* x_tok = x + static_cast<size_t>(tok) * static_cast<size_t>(K);
    for (int i = tid; i < K; i += 256) {
        sx[i] = bf16_u16_to_f32(__ldg(x_tok + i));
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x) * 8 + warp;
    if (e >= E) return;

    const float* w_row = w + static_cast<size_t>(e) * static_cast<size_t>(K);
    float acc = 0.0f;
    const int k4 = K >> 2;
    const float4* sx4 = reinterpret_cast<const float4*>(sx);
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    for (int i = lane; i < k4; i += 32) {
        const float4 xv = sx4[i];
        const float4 wv = __ldg(w4 + i);
        acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        logits_out[tok * E + e] = acc;
    }
}

__global__ void __launch_bounds__(128) edama_k_router_topk_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_w,
    int32_t N,
    int32_t E,
    int32_t top_k,
    int32_t norm_prob,
    float scaling_factor
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    // Up to 8 experts per lane => supports up to E <= 256 in pure registers!
    float scores[8];
    float choices[8];
    int ids[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int e = m * 32 + lane;
        if (e < E) {
            const float lg = __ldg(logits + row * E + e);
            const float sc = 1.0f / (1.0f + expf(-lg));
            scores[m] = sc;
            choices[m] = sc + (bias ? __ldg(bias + e) : 0.0f);
            ids[m] = e;
        } else {
            scores[m] = 0.0f;
            choices[m] = -FLT_MAX;
            ids[m] = 0x7fffffff;
        }
    }

    float picked_w[16];
    int32_t picked_i[16];
    float w_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_c = -FLT_MAX;
        int best_e = 0x7fffffff;
        float best_s = 0.0f;
        int best_m = -1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (choices[m] > best_c || (choices[m] == best_c && ids[m] < best_e)) {
                best_c = choices[m];
                best_e = ids[m];
                best_s = scores[m];
                best_m = m;
            }
        }
        float w_best_c = best_c;
        int w_best_e = best_e;
        float w_best_s = best_s;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float oc = __shfl_xor_sync(0xffffffffu, w_best_c, off);
            const int oe = __shfl_xor_sync(0xffffffffu, w_best_e, off);
            const float os = __shfl_xor_sync(0xffffffffu, w_best_s, off);
            if (oc > w_best_c || (oc == w_best_c && oe < w_best_e)) {
                w_best_c = oc;
                w_best_e = oe;
                w_best_s = os;
            }
        }
        if (best_m >= 0 && best_e == w_best_e) {
            choices[best_m] = -FLT_MAX;
        }
        picked_i[k] = w_best_e;
        picked_w[k] = w_best_s;
        w_sum += w_best_s;
    }

    if (lane < top_k) {
        float fw = picked_w[lane];
        if (norm_prob) {
            fw /= (w_sum + 1e-20f);
        }
        fw *= scaling_factor;
        out_idx[row * top_k + lane] = picked_i[lane];
        out_w[row * top_k + lane] = fw;
    }
}

// -----------------------------------------------------------------------------
// Fused Mamba2 CausalConv1d + Selective State Update (T = 1..16)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(256) edama_k_mamba2_conv_step_bf16(
    const uint16_t* __restrict__ proj,
    int32_t proj_stride,
    int32_t bc_offset,
    uint16_t* __restrict__ conv_state,
    uint16_t* __restrict__ step_conv_states,
    const uint16_t* __restrict__ conv_w,
    const uint16_t* __restrict__ conv_b,
    uint16_t* __restrict__ conv_out,
    int32_t T,
    int32_t conv_dim,
    int32_t act_silu
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= conv_dim) return;

    uint16_t s0 = conv_state[c * 4 + 0];
    uint16_t s1 = conv_state[c * 4 + 1];
    uint16_t s2 = conv_state[c * 4 + 2];
    uint16_t s3 = conv_state[c * 4 + 3];

    const float w0 = bf16_u16_to_f32(__ldg(conv_w + c * 4 + 0));
    const float w1 = bf16_u16_to_f32(__ldg(conv_w + c * 4 + 1));
    const float w2 = bf16_u16_to_f32(__ldg(conv_w + c * 4 + 2));
    const float w3 = bf16_u16_to_f32(__ldg(conv_w + c * 4 + 3));
    const float b = (conv_b != nullptr) ? bf16_u16_to_f32(__ldg(conv_b + c)) : 0.0f;

    for (int t = 0; t < T; ++t) {
        const uint16_t x_u16 = __ldg(proj + static_cast<size_t>(t) * static_cast<size_t>(proj_stride) + bc_offset + c);
        float acc = b;
        acc = fmaf(w0, bf16_u16_to_f32(s1), acc);
        acc = fmaf(w1, bf16_u16_to_f32(s2), acc);
        acc = fmaf(w2, bf16_u16_to_f32(s3), acc);
        acc = fmaf(w3, bf16_u16_to_f32(x_u16), acc);
        if (act_silu) {
            acc = silu_f32(acc);
        }
        conv_out[static_cast<size_t>(t) * static_cast<size_t>(conv_dim) + c] = f32_to_bf16_u16(acc);
        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = x_u16;
        if (step_conv_states != nullptr) {
            uint16_t* dst = step_conv_states + (static_cast<size_t>(t) * static_cast<size_t>(conv_dim) + c) * 4u;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
            dst[3] = s3;
        }
    }
    if (step_conv_states == nullptr) {
        conv_state[c * 4 + 0] = s0;
        conv_state[c * 4 + 1] = s1;
        conv_state[c * 4 + 2] = s2;
        conv_state[c * 4 + 3] = s3;
    }
}

__global__ void __launch_bounds__(128) edama_k_mamba2_ssd_step_bf16(
    const uint16_t* __restrict__ conv_out,
    const uint16_t* __restrict__ proj,
    int32_t proj_stride,
    int32_t dt_offset,
    float* __restrict__ rec_state,
    float* __restrict__ step_rec_states,
    const float* __restrict__ A_log,
    const float* __restrict__ D_param,
    const float* __restrict__ dt_bias,
    uint16_t* __restrict__ scan_out,
    int32_t T,
    int32_t n_heads,
    int32_t head_dim,
    int32_t n_groups,
    int32_t ssm_dim
) {
    // 4 warps/CTA => 4 p-rows per CTA; ssm_dim == 128 => float4 per lane!
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int p = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= n_heads || p >= head_dim) return;

    const int inter_dim = n_heads * head_dim;
    const int bc_group_dim = n_groups * ssm_dim;
    const int conv_dim = inter_dim + 2 * bc_group_dim;
    const int heads_per_group = n_heads / n_groups;
    const int g = h / heads_per_group;

    const float A_val = -expf(__ldg(A_log + h));
    const float D_val = (D_param != nullptr) ? __ldg(D_param + h) : 0.0f;
    const float dt_b = (dt_bias != nullptr) ? __ldg(dt_bias + h) : 0.0f;

    const size_t state_offset = (static_cast<size_t>(h) * static_cast<size_t>(head_dim) + static_cast<size_t>(p)) * static_cast<size_t>(ssm_dim);
    const size_t state_total = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim) * static_cast<size_t>(ssm_dim);

    float4 s4 = *reinterpret_cast<const float4*>(rec_state + state_offset + lane * 4);

    for (int t = 0; t < T; ++t) {
        const uint16_t* c_row = conv_out + static_cast<size_t>(t) * static_cast<size_t>(conv_dim);
        const float x_hp = bf16_u16_to_f32(__ldg(c_row + h * head_dim + p));
        const float dt_in = bf16_u16_to_f32(__ldg(proj + static_cast<size_t>(t) * static_cast<size_t>(proj_stride) + dt_offset + h));
        const float dt_val = softplus_f32(dt_in + dt_b);
        const float dA = expf(dt_val * A_val);
        const float dt_x = dt_val * x_hp;

        const uint16_t* b_ptr = c_row + inter_dim + g * ssm_dim + lane * 4;
        const uint16_t* c_ptr = c_row + inter_dim + bc_group_dim + g * ssm_dim + lane * 4;
        const uint64_t b_u64 = *reinterpret_cast<const uint64_t*>(b_ptr);
        const uint64_t c_u64 = *reinterpret_cast<const uint64_t*>(c_ptr);

        const float b0 = bf16_u16_to_f32(static_cast<uint16_t>(b_u64 & 0xFFFFull));
        const float b1 = bf16_u16_to_f32(static_cast<uint16_t>((b_u64 >> 16) & 0xFFFFull));
        const float b2 = bf16_u16_to_f32(static_cast<uint16_t>((b_u64 >> 32) & 0xFFFFull));
        const float b3 = bf16_u16_to_f32(static_cast<uint16_t>((b_u64 >> 48) & 0xFFFFull));

        const float c0 = bf16_u16_to_f32(static_cast<uint16_t>(c_u64 & 0xFFFFull));
        const float c1 = bf16_u16_to_f32(static_cast<uint16_t>((c_u64 >> 16) & 0xFFFFull));
        const float c2 = bf16_u16_to_f32(static_cast<uint16_t>((c_u64 >> 32) & 0xFFFFull));
        const float c3 = bf16_u16_to_f32(static_cast<uint16_t>((c_u64 >> 48) & 0xFFFFull));

        s4.x = fmaf(s4.x, dA, dt_x * b0);
        s4.y = fmaf(s4.y, dA, dt_x * b1);
        s4.z = fmaf(s4.z, dA, dt_x * b2);
        s4.w = fmaf(s4.w, dA, dt_x * b3);

        if (step_rec_states != nullptr) {
            *reinterpret_cast<float4*>(step_rec_states + static_cast<size_t>(t) * state_total + state_offset + lane * 4) = s4;
        }

        float dot = fmaf(s4.x, c0, fmaf(s4.y, c1, fmaf(s4.z, c2, s4.w * c3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) {
            const float out_val = fmaf(D_val, x_hp, dot);
            scan_out[static_cast<size_t>(t) * static_cast<size_t>(inter_dim) + h * head_dim + p] = f32_to_bf16_u16(out_val);
        }
    }

    if (step_rec_states == nullptr) {
        *reinterpret_cast<float4*>(rec_state + state_offset + lane * 4) = s4;
    }
}

// -----------------------------------------------------------------------------
// Fused Static-KV Online-Softmax GQA Flash-Decode (T = 1..16, head_dim = 128)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(256) edama_k_kv_append_bf16(
    const uint16_t* __restrict__ k_new,
    const uint16_t* __restrict__ v_new,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ cur_pos_ptr,
    int32_t T,
    int32_t kv_dim,
    int32_t max_cache_len
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = T * kv_dim;
    if (idx >= total) return;
    const int t = idx / kv_dim;
    const int d = idx - t * kv_dim;
    const int dst_pos = __ldg(cur_pos_ptr) + t;
    if (dst_pos < 0 || dst_pos >= max_cache_len) return;
    const size_t dst_off = static_cast<size_t>(dst_pos) * static_cast<size_t>(kv_dim) + static_cast<size_t>(d);
    k_cache[dst_off] = __ldg(k_new + idx);
    v_cache[dst_off] = __ldg(v_new + idx);
}

__global__ void __launch_bounds__(128) edama_k_gqa_decode_h128_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ cur_pos_ptr,
    uint16_t* __restrict__ out,
    int32_t T,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t max_cache_len,
    float scale
) {
    // head_dim == 128: 4 warps/CTA, each lane holds 4 elements (lane*4 .. lane*4+3)
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][128];

    const int qh = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (qh >= n_q_heads || t >= T) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col4 = lane * 4;
    const int kv_groups = n_q_heads / n_kv_heads;
    const int kvh = qh / kv_groups;
    const int q_stride = n_q_heads * 128;
    const int kv_stride = n_kv_heads * 128;

    int max_pos = __ldg(cur_pos_ptr) + t;
    if (max_pos >= max_cache_len) max_pos = max_cache_len - 1;

    const uint64_t q_u64 = *reinterpret_cast<const uint64_t*>(q + static_cast<size_t>(t) * q_stride + qh * 128 + col4);
    const float q0 = bf16_u16_to_f32(static_cast<uint16_t>(q_u64 & 0xFFFFull)) * scale;
    const float q1 = bf16_u16_to_f32(static_cast<uint16_t>((q_u64 >> 16) & 0xFFFFull)) * scale;
    const float q2 = bf16_u16_to_f32(static_cast<uint16_t>((q_u64 >> 32) & 0xFFFFull)) * scale;
    const float q3 = bf16_u16_to_f32(static_cast<uint16_t>((q_u64 >> 48) & 0xFFFFull)) * scale;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int s = warp; s <= max_pos; s += 4) {
        const size_t kv_off = static_cast<size_t>(s) * kv_stride + kvh * 128 + col4;
        const uint64_t k_u64 = *reinterpret_cast<const uint64_t*>(k_cache + kv_off);
        const float k0 = bf16_u16_to_f32(static_cast<uint16_t>(k_u64 & 0xFFFFull));
        const float k1 = bf16_u16_to_f32(static_cast<uint16_t>((k_u64 >> 16) & 0xFFFFull));
        const float k2 = bf16_u16_to_f32(static_cast<uint16_t>((k_u64 >> 32) & 0xFFFFull));
        const float k3 = bf16_u16_to_f32(static_cast<uint16_t>((k_u64 >> 48) & 0xFFFFull));

        float score = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            score += __shfl_xor_sync(0xffffffffu, score, off);
        }

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float beta = expf(score - m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;

        const uint64_t v_u64 = *reinterpret_cast<const uint64_t*>(v_cache + kv_off);
        const float v0 = bf16_u16_to_f32(static_cast<uint16_t>(v_u64 & 0xFFFFull));
        const float v1 = bf16_u16_to_f32(static_cast<uint16_t>((v_u64 >> 16) & 0xFFFFull));
        const float v2 = bf16_u16_to_f32(static_cast<uint16_t>((v_u64 >> 32) & 0xFFFFull));
        const float v3 = bf16_u16_to_f32(static_cast<uint16_t>((v_u64 >> 48) & 0xFFFFull));

        a0 = fmaf(v0, beta, a0 * alpha);
        a1 = fmaf(v1, beta, a1 * alpha);
        a2 = fmaf(v2, beta, a2 * alpha);
        a3 = fmaf(v3, beta, a3 * alpha);
    }

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    s_acc[warp][col4 + 0] = a0;
    s_acc[warp][col4 + 1] = a1;
    s_acc[warp][col4 + 2] = a2;
    s_acc[warp][col4 + 3] = a3;
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    float m_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) m_max = fmaxf(m_max, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_val = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - m_max);
            l_tot += s_l[w] * scale_w;
            o_val += s_acc[w][tid] * scale_w;
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[static_cast<size_t>(t) * q_stride + qh * 128 + tid] = f32_to_bf16_u16(o_val * inv_l);
}

__global__ void __launch_bounds__(32) edama_k_add_i32_scalar(
    int32_t* __restrict__ ptr,
    int32_t delta
) {
    if (threadIdx.x == 0) {
        ptr[0] += delta;
    }
}

// =============================================================================
// Host C ABI Entrypoints
// =============================================================================

EDAMA_CUDA_API int32_t edama_cuda_moe_version(void) {
    return 300;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_int4_forward(
    const void* x,
    const void* top_k_idx,
    const void* top_k_w,
    const uint8_t* up_packed,
    const uint16_t* up_scales_bf16,
    const uint8_t* down_packed,
    const uint16_t* down_scales_bf16,
    float* hidden_ws,
    float* out_f32_ws,
    void* out,
    int32_t T,
    int32_t K,
    int32_t M,
    int32_t E,
    int32_t top_k,
    int32_t x_dtype,
    int32_t w_dtype,
    int32_t idx_is_i64,
    int32_t is_relu2,
    int32_t is_w4a8,
    void* stream_ptr
) {
    if (T <= 0 || K <= 0 || M <= 0 || E <= 0 || top_k <= 0) return 0;
    if ((K & 63) != 0 || (M & 63) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const size_t smem_up = (static_cast<size_t>(K) + 16u) * sizeof(float);
    const size_t smem_dn = (static_cast<size_t>(M) + 16u) * sizeof(float);
    if (smem_up > 49152u || smem_dn > 49152u) return -2;

    const size_t x_eb = dtype_elem_bytes(x_dtype);
    const size_t w_eb = dtype_elem_bytes(w_dtype);
    const size_t idx_eb = idx_is_i64 ? 8u : 4u;
    constexpr int32_t T_CHUNK = 256;

    for (int32_t t0 = 0; t0 < T; t0 += T_CHUNK) {
        const int32_t tc = (t0 + T_CHUNK <= T) ? T_CHUNK : (T - t0);
        const int32_t S = tc * top_k;
        const uint64_t out_elems = static_cast<uint64_t>(tc) * static_cast<uint64_t>(K);
        const void* x_c = static_cast<const uint8_t*>(x) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;
        const void* idx_c = static_cast<const uint8_t*>(top_k_idx) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * idx_eb;
        const void* w_c = static_cast<const uint8_t*>(top_k_w) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * w_eb;
        void* out_c = static_cast<uint8_t*>(out) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;

        float* accum_buf = (x_dtype == 2) ? reinterpret_cast<float*>(out_c) : out_f32_ws;
        if (x_dtype == 2) {
            if (cudaMemsetAsync(accum_buf, 0, static_cast<size_t>(out_elems) * sizeof(float), stream) != cudaSuccess) return -3;
        }

        const dim3 grid_up(static_cast<unsigned>((M + 31) / 32), static_cast<unsigned>(S));
        edama_k_moe_up_int4<<<grid_up, 256, smem_up, stream>>>(
            x_c, idx_c, up_packed, up_scales_bf16, hidden_ws,
            K, M, E, top_k, x_dtype, idx_is_i64, is_relu2, is_w4a8);

        const dim3 grid_dn(static_cast<unsigned>((K + 31) / 32), static_cast<unsigned>(S));
        edama_k_moe_dn_int4<<<grid_dn, 256, smem_dn, stream>>>(
            hidden_ws, idx_c, w_c, down_packed, down_scales_bf16, accum_buf,
            K, M, E, top_k, idx_is_i64, w_dtype, is_w4a8);

        if (x_dtype != 2) {
            const unsigned blks = static_cast<unsigned>((out_elems + 255ull) / 256ull);
            edama_k_cast_out<<<blks, 256, 0, stream>>>(accum_buf, out_c, out_elems, x_dtype, 1);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_ternary_forward(
    const void* x,
    const void* top_k_idx,
    const void* top_k_w,
    const uint8_t* up_q2,
    const uint16_t* up_scales_fp16,
    const uint8_t* down_q2,
    const uint16_t* down_scales_fp16,
    float* hidden_ws,
    float* out_f32_ws,
    void* out,
    int32_t T,
    int32_t K,
    int32_t M,
    int32_t E,
    int32_t top_k,
    int32_t x_dtype,
    int32_t w_dtype,
    int32_t idx_is_i64,
    int32_t is_relu2,
    void* stream_ptr
) {
    if (T <= 0 || K <= 0 || M <= 0 || E <= 0 || top_k <= 0) return 0;
    if ((K & 63) != 0 || (M & 63) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const size_t smem_up = (static_cast<size_t>(K) + 16u) * sizeof(float);
    const size_t smem_dn = (static_cast<size_t>(M) + 16u) * sizeof(float);
    if (smem_up > 49152u || smem_dn > 49152u) return -2;

    const size_t x_eb = dtype_elem_bytes(x_dtype);
    const size_t w_eb = dtype_elem_bytes(w_dtype);
    const size_t idx_eb = idx_is_i64 ? 8u : 4u;
    constexpr int32_t T_CHUNK = 256;

    for (int32_t t0 = 0; t0 < T; t0 += T_CHUNK) {
        const int32_t tc = (t0 + T_CHUNK <= T) ? T_CHUNK : (T - t0);
        const int32_t S = tc * top_k;
        const uint64_t out_elems = static_cast<uint64_t>(tc) * static_cast<uint64_t>(K);
        const void* x_c = static_cast<const uint8_t*>(x) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;
        const void* idx_c = static_cast<const uint8_t*>(top_k_idx) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * idx_eb;
        const void* w_c = static_cast<const uint8_t*>(top_k_w) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * w_eb;
        void* out_c = static_cast<uint8_t*>(out) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;

        float* accum_buf = (x_dtype == 2) ? reinterpret_cast<float*>(out_c) : out_f32_ws;
        if (x_dtype == 2) {
            if (cudaMemsetAsync(accum_buf, 0, static_cast<size_t>(out_elems) * sizeof(float), stream) != cudaSuccess) return -3;
        }

        const dim3 grid_up(static_cast<unsigned>((M + 31) / 32), static_cast<unsigned>(S));
        edama_k_moe_up_q2<<<grid_up, 256, smem_up, stream>>>(
            x_c, idx_c, up_q2, up_scales_fp16, hidden_ws,
            K, M, E, top_k, x_dtype, idx_is_i64, is_relu2);

        const dim3 grid_dn(static_cast<unsigned>((K + 31) / 32), static_cast<unsigned>(S));
        edama_k_moe_dn_q2<<<grid_dn, 256, smem_dn, stream>>>(
            hidden_ws, idx_c, w_c, down_q2, down_scales_fp16, accum_buf,
            K, M, E, top_k, idx_is_i64, w_dtype);

        if (x_dtype != 2) {
            const unsigned blks = static_cast<unsigned>((out_elems + 255ull) / 256ull);
            edama_k_cast_out<<<blks, 256, 0, stream>>>(accum_buf, out_c, out_elems, x_dtype, 1);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_rmsnorm_bf16(
    const void* x, const void* w, void* out,
    int32_t N, int32_t D, float eps, void* stream_ptr
) {
    if (N <= 0 || D <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    edama_k_rmsnorm_bf16<<<static_cast<unsigned>(N), 256, 0, stream>>>(
        static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w),
        static_cast<uint16_t*>(out), D, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_rmsnorm_gated_bf16(
    const void* x, const void* gate, int32_t gate_stride,
    const void* w, void* out,
    int32_t N, int32_t D, int32_t group_size, float eps, void* stream_ptr
) {
    if (N <= 0 || D <= 0 || group_size <= 0 || (D % group_size) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const dim3 grid(static_cast<unsigned>(D / group_size), static_cast<unsigned>(N));
    edama_k_rmsnorm_gated_bf16<<<grid, 128, 0, stream>>>(
        static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate), gate_stride,
        static_cast<const uint16_t*>(w), static_cast<uint16_t*>(out), D, group_size, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_err_norm_mod_bf16(
    const void* h_cur, const void* h_0,
    const void* block_w, const void* err_w, const void* err_scale_ptr,
    void* out, int32_t N, int32_t D, float eps_block, float eps_err, void* stream_ptr
) {
    if (N <= 0 || D <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    edama_k_moe_err_norm_mod_bf16<<<static_cast<unsigned>(N), 256, 0, stream>>>(
        static_cast<const uint16_t*>(h_cur), static_cast<const uint16_t*>(h_0),
        static_cast<const uint16_t*>(block_w), static_cast<const uint16_t*>(err_w),
        static_cast<const float*>(err_scale_ptr), static_cast<uint16_t*>(out),
        D, eps_block, eps_err);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_rec_epilogue_bf16(
    const void* h_cur, const void* shared_d, const void* assoc_d,
    const void* shared_gate_ptr, float scaling, void* out,
    int32_t total_elems, void* stream_ptr
) {
    if (total_elems <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const unsigned blks = static_cast<unsigned>((total_elems + 255) / 256);
    edama_k_moe_rec_epilogue_bf16<<<blks, 256, 0, stream>>>(
        static_cast<const uint16_t*>(h_cur), static_cast<const uint16_t*>(shared_d),
        static_cast<const uint16_t*>(assoc_d), static_cast<const float*>(shared_gate_ptr),
        scaling, static_cast<uint16_t*>(out), total_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_relu2_bf16(
    const void* x, void* out, int32_t total_elems, void* stream_ptr
) {
    if (total_elems <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const unsigned blks = static_cast<unsigned>((total_elems + 255) / 256);
    edama_k_relu2_bf16<<<blks, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), total_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_rank_recurrent_bf16(
    const void* z, void* out,
    int32_t N, int32_t rank, int32_t n_steps, float eps,
    const void* nw0, const void* pw0,
    const void* nw1, const void* pw1,
    const void* nw2, const void* pw2,
    const void* nw3, const void* pw3,
    void* stream_ptr
) {
    if (N <= 0 || rank <= 0) return 0;
    if (rank > 128 || n_steps < 1 || n_steps > 4) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (rank == 32) {
        const unsigned blks = static_cast<unsigned>((N + 3) / 4);
        edama_k_rank_recurrent_r32_bf16<<<blks, 128, 0, stream>>>(
            static_cast<const uint16_t*>(z), static_cast<uint16_t*>(out), N, n_steps, eps,
            static_cast<const uint16_t*>(nw0), static_cast<const uint16_t*>(pw0),
            static_cast<const uint16_t*>(nw1), static_cast<const uint16_t*>(pw1),
            static_cast<const uint16_t*>(nw2), static_cast<const uint16_t*>(pw2),
            static_cast<const uint16_t*>(nw3), static_cast<const uint16_t*>(pw3));
    } else {
        edama_k_rank_recurrent_gen_bf16<<<static_cast<unsigned>(N), 128, 0, stream>>>(
            static_cast<const uint16_t*>(z), static_cast<uint16_t*>(out), rank, n_steps, eps,
            static_cast<const uint16_t*>(nw0), static_cast<const uint16_t*>(pw0),
            static_cast<const uint16_t*>(nw1), static_cast<const uint16_t*>(pw1),
            static_cast<const uint16_t*>(nw2), static_cast<const uint16_t*>(pw2),
            static_cast<const uint16_t*>(nw3), static_cast<const uint16_t*>(pw3));
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_topk_router(
    const void* x_or_logits, int32_t input_is_logits,
    const void* w_f32, const void* bias_f32,
    float* logits_ws, int32_t* out_idx_i32, float* out_w_f32,
    int32_t N, int32_t K, int32_t E, int32_t top_k,
    int32_t norm_prob, float scaling_factor, void* stream_ptr
) {
    if (N <= 0) return 0;
    if (E <= 0 || E > 256 || top_k <= 0 || top_k > 16) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* logits_ptr = static_cast<const float*>(x_or_logits);
    if (!input_is_logits) {
        if ((K & 3) != 0) return -1;
        const size_t smem = static_cast<size_t>(K) * sizeof(float);
        if (smem > 49152u) return -2;
        const dim3 grid_gemv(static_cast<unsigned>((E + 7) / 8), static_cast<unsigned>(N));
        edama_k_router_gemv_bf16<<<grid_gemv, 256, smem, stream>>>(
            static_cast<const uint16_t*>(x_or_logits), static_cast<const float*>(w_f32),
            logits_ws, K, E);
        logits_ptr = logits_ws;
    }
    const unsigned blks_tk = static_cast<unsigned>((N + 3) / 4);
    edama_k_router_topk_f32<<<blks_tk, 128, 0, stream>>>(
        logits_ptr, static_cast<const float*>(bias_f32),
        out_idx_i32, out_w_f32, N, E, top_k, norm_prob, scaling_factor);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_mamba2_step_bf16(
    const void* proj_bf16, int32_t proj_stride,
    void* conv_state_bf16, void* step_conv_bf16,
    const void* conv_w_bf16, const void* conv_b_bf16,
    float* rec_state_f32, float* step_rec_f32,
    const float* A_log_f32, const float* D_f32, const float* dt_bias_f32,
    const void* norm_w_bf16,
    void* conv_ws_bf16, void* scan_ws_bf16, void* out_bf16,
    int32_t T, int32_t inter_dim, int32_t conv_dim,
    int32_t n_heads, int32_t head_dim, int32_t n_groups, int32_t ssm_dim,
    float norm_eps, void* stream_ptr
) {
    if (T <= 0) return 0;
    if (ssm_dim != 128 || inter_dim != n_heads * head_dim) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const unsigned conv_blks = static_cast<unsigned>((conv_dim + 255) / 256);
    edama_k_mamba2_conv_step_bf16<<<conv_blks, 256, 0, stream>>>(
        static_cast<const uint16_t*>(proj_bf16), proj_stride, inter_dim,
        static_cast<uint16_t*>(conv_state_bf16), static_cast<uint16_t*>(step_conv_bf16),
        static_cast<const uint16_t*>(conv_w_bf16), static_cast<const uint16_t*>(conv_b_bf16),
        static_cast<uint16_t*>(conv_ws_bf16), T, conv_dim, 1);

    const dim3 grid_ssd(static_cast<unsigned>((head_dim + 3) / 4), static_cast<unsigned>(n_heads));
    edama_k_mamba2_ssd_step_bf16<<<grid_ssd, 128, 0, stream>>>(
        static_cast<const uint16_t*>(conv_ws_bf16),
        static_cast<const uint16_t*>(proj_bf16), proj_stride, inter_dim + conv_dim,
        rec_state_f32, step_rec_f32, A_log_f32, D_f32, dt_bias_f32,
        static_cast<uint16_t*>(scan_ws_bf16), T, n_heads, head_dim, n_groups, ssm_dim);

    const int32_t group_size = inter_dim / n_groups;
    const dim3 grid_norm(static_cast<unsigned>(n_groups), static_cast<unsigned>(T));
    edama_k_rmsnorm_gated_bf16<<<grid_norm, 128, 0, stream>>>(
        static_cast<const uint16_t*>(scan_ws_bf16),
        static_cast<const uint16_t*>(proj_bf16), proj_stride,
        static_cast<const uint16_t*>(norm_w_bf16),
        static_cast<uint16_t*>(out_bf16), inter_dim, group_size, norm_eps);

    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_gqa_decode_bf16(
    const void* q_bf16, const void* k_new_bf16, const void* v_new_bf16,
    void* k_cache_bf16, void* v_cache_bf16,
    int32_t* cur_pos_ptr, void* out_bf16,
    int32_t T, int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim,
    int32_t max_cache_len, float scale, int32_t advance_pos, void* stream_ptr
) {
    if (T <= 0) return 0;
    if (head_dim != 128 || (n_q_heads % n_kv_heads) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const int32_t kv_dim = n_kv_heads * 128;
    const unsigned append_blks = static_cast<unsigned>((T * kv_dim + 255) / 256);
    edama_k_kv_append_bf16<<<append_blks, 256, 0, stream>>>(
        static_cast<const uint16_t*>(k_new_bf16), static_cast<const uint16_t*>(v_new_bf16),
        static_cast<uint16_t*>(k_cache_bf16), static_cast<uint16_t*>(v_cache_bf16),
        cur_pos_ptr, T, kv_dim, max_cache_len);

    const dim3 grid_attn(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(T));
    edama_k_gqa_decode_h128_bf16<<<grid_attn, 128, 0, stream>>>(
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint16_t*>(k_cache_bf16), static_cast<const uint16_t*>(v_cache_bf16),
        cur_pos_ptr, static_cast<uint16_t*>(out_bf16),
        T, n_q_heads, n_kv_heads, max_cache_len, scale);

    if (advance_pos != 0) {
        edama_k_add_i32_scalar<<<1, 32, 0, stream>>>(cur_pos_ptr, advance_pos);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

} // extern "C"
