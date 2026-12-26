// src/edama_studio/csrc/edama_cuda_driver_loader.cpp
// Lightweight POSIX C++17 CUDA Driver API loader v301 for WSL2 / Linux environments without nvcc installed.
// Dynamically opens libcuda.so.1, loads the precompiled sm_86+sm_120 edama_cuda_moe.fatbin into the
// active PyTorch CUDA context, and exposes the identical v300 C ABI as edama_cuda_moe.cu.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <vector>

#define EDAMA_CUDA_API __attribute__((visibility("default")))

namespace {

using CUresult = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = uint64_t;

using FnCuCtxGetCurrent = CUresult (*)(CUcontext*);
using FnCuModuleLoadData = CUresult (*)(CUmodule*, const void*);
using FnCuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using FnCuMemsetD32Async = CUresult (*)(CUdeviceptr, uint32_t, size_t, CUstream);
using FnCuLaunchKernel = CUresult (*)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream,
    void**, void**);

struct CudaDriverApi {
    void* handle = nullptr;
    FnCuCtxGetCurrent cuCtxGetCurrent = nullptr;
    FnCuModuleLoadData cuModuleLoadData = nullptr;
    FnCuModuleGetFunction cuModuleGetFunction = nullptr;
    FnCuMemsetD32Async cuMemsetD32Async = nullptr;
    FnCuLaunchKernel cuLaunchKernel = nullptr;
    std::vector<char> fatbin_bytes;
    bool ok = false;
};

struct ModuleFns {
    CUmodule mod = nullptr;
    CUfunction up_int4 = nullptr;
    CUfunction dn_int4 = nullptr;
    CUfunction up_q2 = nullptr;
    CUfunction dn_q2 = nullptr;
    CUfunction cast_out = nullptr;
    CUfunction rmsnorm = nullptr;
    CUfunction rmsnorm_gated = nullptr;
    CUfunction moe_err_norm_mod = nullptr;
    CUfunction moe_rec_epilogue = nullptr;
    CUfunction relu2 = nullptr;
    CUfunction rank_rec_r32 = nullptr;
    CUfunction rank_rec_gen = nullptr;
    CUfunction router_gemv = nullptr;
    CUfunction router_topk = nullptr;
    CUfunction mamba_conv_step = nullptr;
    CUfunction mamba_ssd_step = nullptr;
    CUfunction kv_append = nullptr;
    CUfunction gqa_decode_h128 = nullptr;
    CUfunction add_i32_scalar = nullptr;
};

std::mutex g_mtx;
CudaDriverApi g_api;
bool g_init_tried = false;
std::unordered_map<void*, ModuleFns> g_ctx_mods;

size_t dtype_elem_bytes(int dt) {
    return (dt == 2) ? 4u : 2u;
}

bool ensure_driver_api() {
    if (g_init_tried) return g_api.ok;
    g_init_tried = true;
    const char* fb_path = std::getenv("EDAMA_CUDA_FATBIN_PATH");
    if (!fb_path || !fb_path[0]) {
#ifdef EDAMA_DEFAULT_FATBIN_PATH
        fb_path = EDAMA_DEFAULT_FATBIN_PATH;
#else
        return false;
#endif
    }
    std::ifstream ifs(fb_path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    g_api.fatbin_bytes.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(g_api.fatbin_bytes.data(), sz)) return false;

    g_api.handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_api.handle) g_api.handle = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_api.handle) return false;

    g_api.cuCtxGetCurrent = reinterpret_cast<FnCuCtxGetCurrent>(dlsym(g_api.handle, "cuCtxGetCurrent"));
    g_api.cuModuleLoadData = reinterpret_cast<FnCuModuleLoadData>(dlsym(g_api.handle, "cuModuleLoadData"));
    g_api.cuModuleGetFunction = reinterpret_cast<FnCuModuleGetFunction>(dlsym(g_api.handle, "cuModuleGetFunction"));
    g_api.cuMemsetD32Async = reinterpret_cast<FnCuMemsetD32Async>(dlsym(g_api.handle, "cuMemsetD32Async_ptsz"));
    if (!g_api.cuMemsetD32Async) {
        g_api.cuMemsetD32Async = reinterpret_cast<FnCuMemsetD32Async>(dlsym(g_api.handle, "cuMemsetD32Async"));
    }
    g_api.cuLaunchKernel = reinterpret_cast<FnCuLaunchKernel>(dlsym(g_api.handle, "cuLaunchKernel_ptsz"));
    if (!g_api.cuLaunchKernel) {
        g_api.cuLaunchKernel = reinterpret_cast<FnCuLaunchKernel>(dlsym(g_api.handle, "cuLaunchKernel"));
    }
    g_api.ok = g_api.cuCtxGetCurrent && g_api.cuModuleLoadData && g_api.cuModuleGetFunction &&
               g_api.cuMemsetD32Async && g_api.cuLaunchKernel;
    return g_api.ok;
}

const ModuleFns* get_ctx_fns() {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (!ensure_driver_api()) return nullptr;
    CUcontext ctx = nullptr;
    if (g_api.cuCtxGetCurrent(&ctx) != 0 || !ctx) return nullptr;
    auto it = g_ctx_mods.find(ctx);
    if (it != g_ctx_mods.end()) return &it->second;

    ModuleFns fns{};
    if (g_api.cuModuleLoadData(&fns.mod, g_api.fatbin_bytes.data()) != 0) return nullptr;
    auto req = [&](CUfunction* dst, const char* sym) -> bool {
        return g_api.cuModuleGetFunction(dst, fns.mod, sym) == 0 && *dst != nullptr;
    };
    if (!req(&fns.up_int4, "edama_k_moe_up_int4")) return nullptr;
    if (!req(&fns.dn_int4, "edama_k_moe_dn_int4")) return nullptr;
    if (!req(&fns.up_q2, "edama_k_moe_up_q2")) return nullptr;
    if (!req(&fns.dn_q2, "edama_k_moe_dn_q2")) return nullptr;
    if (!req(&fns.cast_out, "edama_k_cast_out")) return nullptr;
    if (!req(&fns.rmsnorm, "edama_k_rmsnorm_bf16")) return nullptr;
    if (!req(&fns.rmsnorm_gated, "edama_k_rmsnorm_gated_bf16")) return nullptr;
    if (!req(&fns.moe_err_norm_mod, "edama_k_moe_err_norm_mod_bf16")) return nullptr;
    if (!req(&fns.moe_rec_epilogue, "edama_k_moe_rec_epilogue_bf16")) return nullptr;
    if (!req(&fns.relu2, "edama_k_relu2_bf16")) return nullptr;
    if (!req(&fns.rank_rec_r32, "edama_k_rank_recurrent_r32_bf16")) return nullptr;
    if (!req(&fns.rank_rec_gen, "edama_k_rank_recurrent_gen_bf16")) return nullptr;
    if (!req(&fns.router_gemv, "edama_k_router_gemv_bf16")) return nullptr;
    if (!req(&fns.router_topk, "edama_k_router_topk_f32")) return nullptr;
    if (!req(&fns.mamba_conv_step, "edama_k_mamba2_conv_step_bf16")) return nullptr;
    if (!req(&fns.mamba_ssd_step, "edama_k_mamba2_ssd_step_bf16")) return nullptr;
    if (!req(&fns.kv_append, "edama_k_kv_append_bf16")) return nullptr;
    if (!req(&fns.gqa_decode_h128, "edama_k_gqa_decode_h128_bf16")) return nullptr;
    if (!req(&fns.add_i32_scalar, "edama_k_add_i32_scalar")) return nullptr;
    auto ins = g_ctx_mods.emplace(ctx, fns);
    return &ins.first->second;
}

} // namespace

extern "C" {

EDAMA_CUDA_API int32_t edama_cuda_moe_version(void) {
    return 301;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_int4_forward(
    const void* x, const void* top_k_idx, const void* top_k_w,
    const uint8_t* up_packed, const uint16_t* up_scales_bf16,
    const uint8_t* down_packed, const uint16_t* down_scales_bf16,
    float* hidden_ws, float* out_f32_ws, void* out,
    int32_t T, int32_t K, int32_t M, int32_t E, int32_t top_k,
    int32_t x_dtype, int32_t w_dtype, int32_t idx_is_i64, int32_t is_relu2, int32_t is_w4a8,
    void* stream_ptr
) {
    if (T <= 0 || K <= 0 || M <= 0 || E <= 0 || top_k <= 0) return 0;
    if ((K & 63) != 0 || (M & 63) != 0) return -1;
    const size_t smem_up = (static_cast<size_t>(K) + 16u) * sizeof(float);
    const size_t smem_dn = (static_cast<size_t>(M) + 16u) * sizeof(float);
    if (smem_up > 49152u || smem_dn > 49152u) return -2;

    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    CUstream stream = reinterpret_cast<CUstream>(stream_ptr);
    const size_t x_eb = dtype_elem_bytes(x_dtype);
    const size_t w_eb = dtype_elem_bytes(w_dtype);
    const size_t idx_eb = idx_is_i64 ? 8u : 4u;
    constexpr int32_t T_CHUNK = 256;

    for (int32_t t0 = 0; t0 < T; t0 += T_CHUNK) {
        const int32_t tc = (t0 + T_CHUNK <= T) ? T_CHUNK : (T - t0);
        const unsigned S = static_cast<unsigned>(tc * top_k);
        uint64_t out_elems = static_cast<uint64_t>(tc) * static_cast<uint64_t>(K);
        const void* x_c = static_cast<const uint8_t*>(x) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;
        const void* idx_c = static_cast<const uint8_t*>(top_k_idx) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * idx_eb;
        const void* w_c = static_cast<const uint8_t*>(top_k_w) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * w_eb;
        void* out_c = static_cast<uint8_t*>(out) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;

        float* accum_buf = (x_dtype == 2) ? reinterpret_cast<float*>(out_c) : out_f32_ws;
        if (x_dtype == 2) {
            if (g_api.cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(accum_buf), 0u, static_cast<size_t>(out_elems), stream) != 0) return -3;
        }

        void* args_up[] = {
            &x_c, &idx_c, &up_packed, &up_scales_bf16, &hidden_ws,
            &K, &M, &E, &top_k, &x_dtype, &idx_is_i64, &is_relu2, &is_w4a8
        };
        if (g_api.cuLaunchKernel(fns->up_int4, static_cast<unsigned>((M + 31) / 32), S, 1u, 256u, 1u, 1u, static_cast<unsigned>(smem_up), stream, args_up, nullptr) != 0) return -4;

        void* args_dn[] = {
            &hidden_ws, &idx_c, &w_c, &down_packed, &down_scales_bf16, &accum_buf,
            &K, &M, &E, &top_k, &idx_is_i64, &w_dtype, &is_w4a8
        };
        if (g_api.cuLaunchKernel(fns->dn_int4, static_cast<unsigned>((K + 31) / 32), S, 1u, 256u, 1u, 1u, static_cast<unsigned>(smem_dn), stream, args_dn, nullptr) != 0) return -4;

        if (x_dtype != 2) {
            int zero_src = 1;
            void* args_cast[] = {&accum_buf, &out_c, &out_elems, &x_dtype, &zero_src};
            if (g_api.cuLaunchKernel(fns->cast_out, static_cast<unsigned>((out_elems + 255ull) / 256ull), 1u, 1u, 256u, 1u, 1u, 0u, stream, args_cast, nullptr) != 0) return -4;
        }
    }
    return 0;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_ternary_forward(
    const void* x, const void* top_k_idx, const void* top_k_w,
    const uint8_t* up_q2, const uint16_t* up_scales_fp16,
    const uint8_t* down_q2, const uint16_t* down_scales_fp16,
    float* hidden_ws, float* out_f32_ws, void* out,
    int32_t T, int32_t K, int32_t M, int32_t E, int32_t top_k,
    int32_t x_dtype, int32_t w_dtype, int32_t idx_is_i64, int32_t is_relu2,
    void* stream_ptr
) {
    if (T <= 0 || K <= 0 || M <= 0 || E <= 0 || top_k <= 0) return 0;
    if ((K & 63) != 0 || (M & 63) != 0) return -1;
    const size_t smem_up = (static_cast<size_t>(K) + 16u) * sizeof(float);
    const size_t smem_dn = (static_cast<size_t>(M) + 16u) * sizeof(float);
    if (smem_up > 49152u || smem_dn > 49152u) return -2;

    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    CUstream stream = reinterpret_cast<CUstream>(stream_ptr);
    const size_t x_eb = dtype_elem_bytes(x_dtype);
    const size_t w_eb = dtype_elem_bytes(w_dtype);
    const size_t idx_eb = idx_is_i64 ? 8u : 4u;
    constexpr int32_t T_CHUNK = 256;

    for (int32_t t0 = 0; t0 < T; t0 += T_CHUNK) {
        const int32_t tc = (t0 + T_CHUNK <= T) ? T_CHUNK : (T - t0);
        const unsigned S = static_cast<unsigned>(tc * top_k);
        uint64_t out_elems = static_cast<uint64_t>(tc) * static_cast<uint64_t>(K);
        const void* x_c = static_cast<const uint8_t*>(x) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;
        const void* idx_c = static_cast<const uint8_t*>(top_k_idx) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * idx_eb;
        const void* w_c = static_cast<const uint8_t*>(top_k_w) + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * w_eb;
        void* out_c = static_cast<uint8_t*>(out) + static_cast<size_t>(t0) * static_cast<size_t>(K) * x_eb;

        float* accum_buf = (x_dtype == 2) ? reinterpret_cast<float*>(out_c) : out_f32_ws;
        if (x_dtype == 2) {
            if (g_api.cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(accum_buf), 0u, static_cast<size_t>(out_elems), stream) != 0) return -3;
        }

        void* args_up[] = {
            &x_c, &idx_c, &up_q2, &up_scales_fp16, &hidden_ws,
            &K, &M, &E, &top_k, &x_dtype, &idx_is_i64, &is_relu2
        };
        if (g_api.cuLaunchKernel(fns->up_q2, static_cast<unsigned>((M + 31) / 32), S, 1u, 256u, 1u, 1u, static_cast<unsigned>(smem_up), stream, args_up, nullptr) != 0) return -4;

        void* args_dn[] = {
            &hidden_ws, &idx_c, &w_c, &down_q2, &down_scales_fp16, &accum_buf,
            &K, &M, &E, &top_k, &idx_is_i64, &w_dtype
        };
        if (g_api.cuLaunchKernel(fns->dn_q2, static_cast<unsigned>((K + 31) / 32), S, 1u, 256u, 1u, 1u, static_cast<unsigned>(smem_dn), stream, args_dn, nullptr) != 0) return -4;

        if (x_dtype != 2) {
            int zero_src = 1;
            void* args_cast[] = {&accum_buf, &out_c, &out_elems, &x_dtype, &zero_src};
            if (g_api.cuLaunchKernel(fns->cast_out, static_cast<unsigned>((out_elems + 255ull) / 256ull), 1u, 1u, 256u, 1u, 1u, 0u, stream, args_cast, nullptr) != 0) return -4;
        }
    }
    return 0;
}

EDAMA_CUDA_API int32_t edama_cuda_rmsnorm_bf16(
    const void* x, const void* w, void* out,
    int32_t N, int32_t D, float eps, void* stream_ptr
) {
    if (N <= 0 || D <= 0) return 0;
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    void* args[] = {&x, &w, &out, &D, &eps};
    return (g_api.cuLaunchKernel(fns->rmsnorm, static_cast<unsigned>(N), 1u, 1u, 256u, 1u, 1u, 0u, reinterpret_cast<CUstream>(stream_ptr), args, nullptr) == 0) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_rmsnorm_gated_bf16(
    const void* x, const void* gate, int32_t gate_stride,
    const void* w, void* out,
    int32_t N, int32_t D, int32_t group_size, float eps, void* stream_ptr
) {
    if (N <= 0 || D <= 0 || group_size <= 0 || (D % group_size) != 0) return -1;
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    void* args[] = {&x, &gate, &gate_stride, &w, &out, &D, &group_size, &eps};
    return (g_api.cuLaunchKernel(fns->rmsnorm_gated, static_cast<unsigned>(D / group_size), static_cast<unsigned>(N), 1u, 128u, 1u, 1u, 0u, reinterpret_cast<CUstream>(stream_ptr), args, nullptr) == 0) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_err_norm_mod_bf16(
    const void* h_cur, const void* h_0,
    const void* block_w, const void* err_w, const void* err_scale_ptr,
    void* out, int32_t N, int32_t D, float eps_block, float eps_err, void* stream_ptr
) {
    if (N <= 0 || D <= 0) return 0;
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    void* args[] = {&h_cur, &h_0, &block_w, &err_w, &err_scale_ptr, &out, &D, &eps_block, &eps_err};
    return (g_api.cuLaunchKernel(fns->moe_err_norm_mod, static_cast<unsigned>(N), 1u, 1u, 256u, 1u, 1u, 0u, reinterpret_cast<CUstream>(stream_ptr), args, nullptr) == 0) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_moe_rec_epilogue_bf16(
    const void* h_cur, const void* shared_d, const void* assoc_d,
    const void* shared_gate_ptr, float scaling, void* out,
    int32_t total_elems, void* stream_ptr
) {
    if (total_elems <= 0) return 0;
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    void* args[] = {&h_cur, &shared_d, &assoc_d, &shared_gate_ptr, &scaling, &out, &total_elems};
    return (g_api.cuLaunchKernel(fns->moe_rec_epilogue, static_cast<unsigned>((total_elems + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, reinterpret_cast<CUstream>(stream_ptr), args, nullptr) == 0) ? 0 : -4;
}

EDAMA_CUDA_API int32_t edama_cuda_relu2_bf16(
    const void* x, void* out, int32_t total_elems, void* stream_ptr
) {
    if (total_elems <= 0) return 0;
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    void* args[] = {&x, &out, &total_elems};
    return (g_api.cuLaunchKernel(fns->relu2, static_cast<unsigned>((total_elems + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, reinterpret_cast<CUstream>(stream_ptr), args, nullptr) == 0) ? 0 : -4;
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
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    CUstream stream = reinterpret_cast<CUstream>(stream_ptr);
    if (rank == 32) {
        void* args[] = {&z, &out, &N, &n_steps, &eps, &nw0, &pw0, &nw1, &pw1, &nw2, &pw2, &nw3, &pw3};
        return (g_api.cuLaunchKernel(fns->rank_rec_r32, static_cast<unsigned>((N + 3) / 4), 1u, 1u, 128u, 1u, 1u, 0u, stream, args, nullptr) == 0) ? 0 : -4;
    }
    void* args[] = {&z, &out, &rank, &n_steps, &eps, &nw0, &pw0, &nw1, &pw1, &nw2, &pw2, &nw3, &pw3};
    return (g_api.cuLaunchKernel(fns->rank_rec_gen, static_cast<unsigned>(N), 1u, 1u, 128u, 1u, 1u, 0u, stream, args, nullptr) == 0) ? 0 : -4;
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
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    CUstream stream = reinterpret_cast<CUstream>(stream_ptr);
    const void* logits_ptr = x_or_logits;
    if (!input_is_logits) {
        if ((K & 3) != 0) return -1;
        const size_t smem = static_cast<size_t>(K) * sizeof(float);
        if (smem > 49152u) return -2;
        void* args_g[] = {&x_or_logits, &w_f32, &logits_ws, &K, &E};
        if (g_api.cuLaunchKernel(fns->router_gemv, static_cast<unsigned>((E + 7) / 8), static_cast<unsigned>(N), 1u, 256u, 1u, 1u, static_cast<unsigned>(smem), stream, args_g, nullptr) != 0) return -4;
        logits_ptr = logits_ws;
    }
    void* args_tk[] = {&logits_ptr, &bias_f32, &out_idx_i32, &out_w_f32, &N, &E, &top_k, &norm_prob, &scaling_factor};
    return (g_api.cuLaunchKernel(fns->router_topk, static_cast<unsigned>((N + 3) / 4), 1u, 1u, 128u, 1u, 1u, 0u, stream, args_tk, nullptr) == 0) ? 0 : -4;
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
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    CUstream stream = reinterpret_cast<CUstream>(stream_ptr);

    int32_t bc_off = inter_dim;
    int32_t act_silu = 1;
    void* args_conv[] = {
        &proj_bf16, &proj_stride, &bc_off,
        &conv_state_bf16, &step_conv_bf16,
        &conv_w_bf16, &conv_b_bf16, &conv_ws_bf16,
        &T, &conv_dim, &act_silu
    };
    if (g_api.cuLaunchKernel(fns->mamba_conv_step, static_cast<unsigned>((conv_dim + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, stream, args_conv, nullptr) != 0) return -4;

    int32_t dt_off = inter_dim + conv_dim;
    void* args_ssd[] = {
        &conv_ws_bf16, &proj_bf16, &proj_stride, &dt_off,
        &rec_state_f32, &step_rec_f32,
        &A_log_f32, &D_f32, &dt_bias_f32, &scan_ws_bf16,
        &T, &n_heads, &head_dim, &n_groups, &ssm_dim
    };
    if (g_api.cuLaunchKernel(fns->mamba_ssd_step, static_cast<unsigned>((head_dim + 3) / 4), static_cast<unsigned>(n_heads), 1u, 128u, 1u, 1u, 0u, stream, args_ssd, nullptr) != 0) return -4;

    int32_t group_size = inter_dim / n_groups;
    void* args_norm[] = {&scan_ws_bf16, &proj_bf16, &proj_stride, &norm_w_bf16, &out_bf16, &inter_dim, &group_size, &norm_eps};
    if (g_api.cuLaunchKernel(fns->rmsnorm_gated, static_cast<unsigned>(n_groups), static_cast<unsigned>(T), 1u, 128u, 1u, 1u, 0u, stream, args_norm, nullptr) != 0) return -4;
    return 0;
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
    const ModuleFns* fns = get_ctx_fns();
    if (!fns) return -5;
    CUstream stream = reinterpret_cast<CUstream>(stream_ptr);

    int32_t kv_dim = n_kv_heads * 128;
    void* args_app[] = {&k_new_bf16, &v_new_bf16, &k_cache_bf16, &v_cache_bf16, &cur_pos_ptr, &T, &kv_dim, &max_cache_len};
    if (g_api.cuLaunchKernel(fns->kv_append, static_cast<unsigned>((T * kv_dim + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, stream, args_app, nullptr) != 0) return -4;

    void* args_gqa[] = {&q_bf16, &k_cache_bf16, &v_cache_bf16, &cur_pos_ptr, &out_bf16, &T, &n_q_heads, &n_kv_heads, &max_cache_len, &scale};
    if (g_api.cuLaunchKernel(fns->gqa_decode_h128, static_cast<unsigned>(n_q_heads), static_cast<unsigned>(T), 1u, 128u, 1u, 1u, 0u, stream, args_gqa, nullptr) != 0) return -4;

    if (advance_pos != 0) {
        void* args_add[] = {&cur_pos_ptr, &advance_pos};
        if (g_api.cuLaunchKernel(fns->add_i32_scalar, 1u, 1u, 1u, 32u, 1u, 1u, 0u, stream, args_add, nullptr) != 0) return -4;
    }
    return 0;
}

} // extern "C"
