from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import torch

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
_PKG_CU_PATH = _PKG_DIR / "csrc" / "edama_cuda_moe.cu"
_CU_PATH = _PKG_CU_PATH if _PKG_CU_PATH.is_file() else (_REPO_ROOT / "csrc" / "edama_cuda_moe.cu")
_FATBIN_PATH = _PKG_DIR / "csrc" / "edama_cuda_moe.fatbin"
_LOADER_CPP_PATH = _PKG_DIR / "csrc" / "edama_cuda_driver_loader.cpp"
_CACHE_DIR = Path.home() / ".cache" / "edama-studio"

_LOAD_LOCK = threading.Lock()
_CACHED_CUDA_KERNEL: NativeCudaMoeKernel | None | bool = False
_WS_LOCK = threading.Lock()
_DEVICE_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_AUX_WS: dict[int, dict[str, torch.Tensor]] = {}


@dataclass(frozen=True)
class NativeCudaMoeKernel:
    lib: ctypes.CDLL
    path: Path
    version: int


def _lib_ext() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return ".dll"
    if sys_name == "darwin":
        return ".dylib"
    return ".so"


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.2/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/bin/nvcc",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe",
    ):
        if Path(cand).is_file():
            return cand
    return None


def _bind_cuda_symbols(lib: ctypes.CDLL) -> int:
    lib.edama_cuda_moe_version.argtypes = []
    lib.edama_cuda_moe_version.restype = ctypes.c_int32

    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    f32 = ctypes.c_float

    lib.edama_cuda_moe_int4_forward.argtypes = [
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        vp,
    ]
    lib.edama_cuda_moe_int4_forward.restype = i32

    lib.edama_cuda_moe_ternary_forward.argtypes = [
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        vp,
    ]
    lib.edama_cuda_moe_ternary_forward.restype = i32

    ver = int(lib.edama_cuda_moe_version())
    if ver >= 300:
        lib.edama_cuda_rmsnorm_bf16.argtypes = [vp, vp, vp, i32, i32, f32, vp]
        lib.edama_cuda_rmsnorm_bf16.restype = i32

        lib.edama_cuda_rmsnorm_gated_bf16.argtypes = [vp, vp, i32, vp, vp, i32, i32, i32, f32, vp]
        lib.edama_cuda_rmsnorm_gated_bf16.restype = i32

        lib.edama_cuda_moe_err_norm_mod_bf16.argtypes = [vp, vp, vp, vp, vp, vp, i32, i32, f32, f32, vp]
        lib.edama_cuda_moe_err_norm_mod_bf16.restype = i32

        lib.edama_cuda_moe_rec_epilogue_bf16.argtypes = [vp, vp, vp, vp, f32, vp, i32, vp]
        lib.edama_cuda_moe_rec_epilogue_bf16.restype = i32

        lib.edama_cuda_relu2_bf16.argtypes = [vp, vp, i32, vp]
        lib.edama_cuda_relu2_bf16.restype = i32

        lib.edama_cuda_rank_recurrent_bf16.argtypes = [
            vp, vp, i32, i32, i32, f32,
            vp, vp, vp, vp, vp, vp, vp, vp,
            vp,
        ]
        lib.edama_cuda_rank_recurrent_bf16.restype = i32

        lib.edama_cuda_topk_router.argtypes = [
            vp, i32, vp, vp, vp, vp, vp,
            i32, i32, i32, i32, i32, f32, vp,
        ]
        lib.edama_cuda_topk_router.restype = i32

        lib.edama_cuda_mamba2_step_bf16.argtypes = [
            vp, i32, vp, vp, vp, vp,
            vp, vp, vp, vp, vp, vp,
            vp, vp, vp,
            i32, i32, i32, i32, i32, i32, i32,
            f32, vp,
        ]
        lib.edama_cuda_mamba2_step_bf16.restype = i32

        lib.edama_cuda_gqa_decode_bf16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            i32, i32, i32, i32, i32, f32, i32, vp,
        ]
        lib.edama_cuda_gqa_decode_bf16.restype = i32

    return ver


def _find_vcvars64() -> str | None:
    for cand in (
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    ):
        if Path(cand).is_file():
            return cand
    return None


def _build_cuda_kernel() -> Path | None:
    if not torch.cuda.is_available():
        return None

    archs: list[str] = []
    for d in range(torch.cuda.device_count()):
        maj, minor = torch.cuda.get_device_capability(d)
        tag = f"{maj}{minor}"
        if tag not in archs:
            archs.append(tag)
    if not archs:
        archs = ["86"]

    nvcc = _find_nvcc()
    if nvcc is not None and _CU_PATH.is_file():
        src_hash = hashlib.sha256(_CU_PATH.read_bytes() + ",".join(sorted(archs)).encode()).hexdigest()[:12]
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        out_path = _CACHE_DIR / f"edama_cuda_moe_{src_hash}{_lib_ext()}"
        if out_path.is_file():
            return out_path

        gencodes = " ".join(f"-gencode arch=compute_{a},code=sm_{a}" for a in archs)
        if platform.system().lower() == "windows":
            vcvars = _find_vcvars64()
            if vcvars is not None and shutil.which("cl") is None:
                bat_file = _CACHE_DIR / f"_build_cuda_moe_{src_hash}.bat"
                bat_file.write_text(
                    f'@echo off\r\n'
                    f'call "{vcvars}" >nul 2>&1\r\n'
                    f'if errorlevel 1 exit /b 1\r\n'
                    f'"{nvcc}" -O3 --use_fast_math -std=c++17 -Xcompiler /utf-8 -shared {gencodes} "{_CU_PATH}" -o "{out_path}"\r\n',
                    encoding="utf-8",
                )
                res = subprocess.run(["cmd.exe", "/c", str(bat_file)], cwd=str(_CACHE_DIR), capture_output=True, text=True)
                if res.returncode == 0 and out_path.is_file():
                    return out_path
        cmd = [nvcc, "-O3", "--use_fast_math", "-std=c++17", "-shared"]
        if platform.system().lower() != "windows":
            cmd.extend(["-Xcompiler", "-fPIC"])
        for arch in archs:
            cmd.extend(["-gencode", f"arch=compute_{arch},code=sm_{arch}"])
        cmd.extend([str(_CU_PATH), "-o", str(out_path)])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and out_path.is_file():
            return out_path

    # Fallback for Linux / WSL2 without nvcc: compile lightweight C++17 CUDA Driver API loader against prebuilt fatbin
    if platform.system().lower() != "windows" and _FATBIN_PATH.is_file() and _LOADER_CPP_PATH.is_file():
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is not None:
            fb_hash = hashlib.sha256(_FATBIN_PATH.read_bytes() + _LOADER_CPP_PATH.read_bytes()).hexdigest()[:12]
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            out_so = _CACHE_DIR / f"edama_cuda_moe_drv_{fb_hash}{_lib_ext()}"
            if out_so.is_file():
                return out_so
            cmd_drv = [
                cxx, "-O3", "-std=c++17", "-shared", "-fPIC",
                f'-DEDAMA_DEFAULT_FATBIN_PATH="{_FATBIN_PATH}"',
                str(_LOADER_CPP_PATH), "-ldl", "-o", str(out_so),
            ]
            res_drv = subprocess.run(cmd_drv, capture_output=True, text=True)
            if res_drv.returncode == 0 and out_so.is_file():
                return out_so

    return None


def load_native_cuda_moe(force_rebuild: bool = False) -> NativeCudaMoeKernel | None:
    global _CACHED_CUDA_KERNEL
    with _LOAD_LOCK:
        if not force_rebuild and _CACHED_CUDA_KERNEL is not False:
            return _CACHED_CUDA_KERNEL if isinstance(_CACHED_CUDA_KERNEL, NativeCudaMoeKernel) else None

        if os.environ.get("EDAMA_GPU_MOE_BACKEND", "auto").strip().lower() == "pytorch":
            _CACHED_CUDA_KERNEL = None
            return None

        built = _build_cuda_kernel()
        if built is None:
            _CACHED_CUDA_KERNEL = None
            return None
        try:
            lib = ctypes.CDLL(str(built))
            ver = _bind_cuda_symbols(lib)
            kern = NativeCudaMoeKernel(lib=lib, path=built, version=ver)
            _CACHED_CUDA_KERNEL = kern
            return kern
        except OSError:
            _CACHED_CUDA_KERNEL = None
            return None


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.bfloat16:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.float32:
        return 2
    return -1


def _get_ws(dev: torch.device, t_dim: int, top_k: int, m_dim: int, k_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    t_cap = min(max(t_dim, 64), 256)
    hid_need = t_cap * top_k * m_dim
    out_need = t_cap * k_dim
    with _WS_LOCK:
        pair = _DEVICE_WS.get(dev_idx)
        if pair is None or pair[0].numel() < hid_need or pair[1].numel() < out_need:
            h_ws = torch.empty(max(hid_need, 256 * 8 * m_dim), dtype=torch.float32, device=dev)
            o_ws = torch.zeros(max(out_need, 256 * k_dim), dtype=torch.float32, device=dev)
            pair = (h_ws, o_ws)
            _DEVICE_WS[dev_idx] = pair
        return pair


def _get_aux_ws(dev: torch.device, name: str, numel: int, dtype: torch.dtype) -> torch.Tensor:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with _WS_LOCK:
        d = _AUX_WS.setdefault(dev_idx, {})
        buf = d.get(name)
        if buf is None or buf.numel() < numel or buf.dtype != dtype:
            buf = torch.empty(numel, dtype=dtype, device=dev)
            d[name] = buf
        return buf


def cuda_moe_int4_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    is_w4a8: bool,
    kernel: NativeCudaMoeKernel,
) -> torch.Tensor | None:
    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if t_dim == 0:
        return torch.zeros_like(hidden_states)
    x_dt = _dtype_code(hidden_states.dtype)
    w_dt = _dtype_code(top_k_weights.dtype)
    if x_dt < 0 or w_dt < 0 or top_k_index.dtype not in (torch.int32, torch.int64):
        return None

    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    idx_c = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
    w_c = top_k_weights if top_k_weights.is_contiguous() else top_k_weights.contiguous()

    e_dim, m_dim = int(up_packed.shape[0]), int(up_packed.shape[1])
    top_k = int(idx_c.shape[1])
    h_ws, o_ws = _get_ws(x_c.device, t_dim, top_k, m_dim, k_dim)
    out = torch.empty_like(x_c)
    stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream

    rc = int(
        kernel.lib.edama_cuda_moe_int4_forward(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(idx_c.data_ptr()),
            ctypes.c_void_p(w_c.data_ptr()),
            ctypes.c_void_p(up_packed.data_ptr()),
            ctypes.c_void_p(up_scales.data_ptr()),
            ctypes.c_void_p(down_packed.data_ptr()),
            ctypes.c_void_p(down_scales.data_ptr()),
            ctypes.c_void_p(h_ws.data_ptr()),
            ctypes.c_void_p(o_ws.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            t_dim,
            k_dim,
            m_dim,
            e_dim,
            top_k,
            x_dt,
            w_dt,
            1 if idx_c.dtype == torch.int64 else 0,
            1 if is_relu2 else 0,
            1 if is_w4a8 else 0,
            ctypes.c_void_p(stream_ptr),
        )
    )
    return out if rc == 0 else None


def cuda_moe_ternary_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_q2: torch.Tensor,
    up_scales: torch.Tensor,
    down_q2: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    kernel: NativeCudaMoeKernel,
) -> torch.Tensor | None:
    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if t_dim == 0:
        return torch.zeros_like(hidden_states)
    x_dt = _dtype_code(hidden_states.dtype)
    w_dt = _dtype_code(top_k_weights.dtype)
    if x_dt < 0 or w_dt < 0 or top_k_index.dtype not in (torch.int32, torch.int64):
        return None

    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    idx_c = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
    w_c = top_k_weights if top_k_weights.is_contiguous() else top_k_weights.contiguous()

    e_dim, m_dim = int(up_q2.shape[0]), int(up_q2.shape[1])
    top_k = int(idx_c.shape[1])
    h_ws, o_ws = _get_ws(x_c.device, t_dim, top_k, m_dim, k_dim)
    out = torch.empty_like(x_c)
    stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream

    rc = int(
        kernel.lib.edama_cuda_moe_ternary_forward(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(idx_c.data_ptr()),
            ctypes.c_void_p(w_c.data_ptr()),
            ctypes.c_void_p(up_q2.data_ptr()),
            ctypes.c_void_p(up_scales.data_ptr()),
            ctypes.c_void_p(down_q2.data_ptr()),
            ctypes.c_void_p(down_scales.data_ptr()),
            ctypes.c_void_p(h_ws.data_ptr()),
            ctypes.c_void_p(o_ws.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            t_dim,
            k_dim,
            m_dim,
            e_dim,
            top_k,
            x_dt,
            w_dt,
            1 if idx_c.dtype == torch.int64 else 0,
            1 if is_relu2 else 0,
            ctypes.c_void_p(stream_ptr),
        )
    )
    return out if rc == 0 else None


def cuda_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    kernel: NativeCudaMoeKernel,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if kernel.version < 300 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    d_dim = int(x_c.shape[-1])
    n_rows = int(x_c.numel() // d_dim)
    dst = out if out is not None else torch.empty_like(x_c)
    stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = int(
        kernel.lib.edama_cuda_rmsnorm_bf16(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(weight.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            n_rows,
            d_dim,
            float(eps),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return dst if rc == 0 else None


def cuda_rmsnorm_gated_bf16(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    kernel: NativeCudaMoeKernel,
) -> torch.Tensor | None:
    if kernel.version < 300 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    d_dim = int(x_c.shape[-1])
    n_rows = int(x_c.numel() // d_dim)
    g_ptr = 0
    g_stride = d_dim
    if gate is not None:
        if gate.dtype != torch.bfloat16:
            return None
        if gate.stride(-1) == 1 and gate.ndim >= 2:
            g_ptr = gate.data_ptr()
            g_stride = int(gate.stride(-2))
        else:
            g_c = gate.contiguous()
            g_ptr = g_c.data_ptr()
            g_stride = d_dim
    dst = torch.empty_like(x_c)
    stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = int(
        kernel.lib.edama_cuda_rmsnorm_gated_bf16(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(g_ptr),
            g_stride,
            ctypes.c_void_p(weight.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            n_rows,
            d_dim,
            int(group_size),
            float(eps),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return dst if rc == 0 else None


def cuda_moe_err_norm_mod_bf16(
    h_cur: torch.Tensor,
    h_0: torch.Tensor,
    block_w: torch.Tensor,
    err_w: torch.Tensor,
    err_scale: torch.Tensor,
    eps_block: float,
    eps_err: float,
    kernel: NativeCudaMoeKernel,
) -> torch.Tensor | None:
    if (
        kernel.version < 300
        or h_cur.dtype != torch.bfloat16
        or h_0.dtype != torch.bfloat16
        or block_w.dtype != torch.bfloat16
        or err_w.dtype != torch.bfloat16
        or err_scale.dtype != torch.float32
    ):
        return None
    hc = h_cur if h_cur.is_contiguous() else h_cur.contiguous()
    h0 = h_0 if h_0.is_contiguous() else h_0.contiguous()
    d_dim = int(hc.shape[-1])
    n_rows = int(hc.numel() // d_dim)
    dst = torch.empty_like(hc)
    stream_ptr = torch.cuda.current_stream(hc.device).cuda_stream
    rc = int(
        kernel.lib.edama_cuda_moe_err_norm_mod_bf16(
            ctypes.c_void_p(hc.data_ptr()),
            ctypes.c_void_p(h0.data_ptr()),
            ctypes.c_void_p(block_w.data_ptr()),
            ctypes.c_void_p(err_w.data_ptr()),
            ctypes.c_void_p(err_scale.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            n_rows,
            d_dim,
            float(eps_block),
            float(eps_err),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return dst if rc == 0 else None


def cuda_moe_rec_epilogue_bf16(
    h_cur: torch.Tensor,
    shared_delta: torch.Tensor | None,
    assoc_delta: torch.Tensor,
    shared_gate: torch.Tensor | None,
    scaling: float,
    kernel: NativeCudaMoeKernel,
) -> torch.Tensor | None:
    if kernel.version < 300 or h_cur.dtype != torch.bfloat16 or assoc_delta.dtype != torch.bfloat16:
        return None
    hc = h_cur if h_cur.is_contiguous() else h_cur.contiguous()
    ad = assoc_delta if assoc_delta.is_contiguous() else assoc_delta.contiguous()
    sd_ptr = 0
    sg_ptr = 0
    if shared_delta is not None and shared_gate is not None:
        if shared_delta.dtype != torch.bfloat16 or shared_gate.dtype != torch.float32:
            return None
        sd = shared_delta if shared_delta.is_contiguous() else shared_delta.contiguous()
        sd_ptr = sd.data_ptr()
        sg_ptr = shared_gate.data_ptr()
    dst = torch.empty_like(hc)
    stream_ptr = torch.cuda.current_stream(hc.device).cuda_stream
    rc = int(
        kernel.lib.edama_cuda_moe_rec_epilogue_bf16(
            ctypes.c_void_p(hc.data_ptr()),
            ctypes.c_void_p(sd_ptr),
            ctypes.c_void_p(ad.data_ptr()),
            ctypes.c_void_p(sg_ptr),
            float(scaling),
            ctypes.c_void_p(dst.data_ptr()),
            int(hc.numel()),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return dst if rc == 0 else None


def cuda_relu2_bf16(x: torch.Tensor, kernel: NativeCudaMoeKernel) -> torch.Tensor | None:
    if kernel.version < 300 or x.dtype != torch.bfloat16:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    dst = torch.empty_like(xc)
    stream_ptr = torch.cuda.current_stream(xc.device).cuda_stream
    rc = int(
        kernel.lib.edama_cuda_relu2_bf16(
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            int(xc.numel()),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return dst if rc == 0 else None


def cuda_rank_recurrent_bf16(
    z: torch.Tensor,
    step_ptrs: tuple[int, int, int, int, int, int, int, int],
    n_steps: int,
    eps: float,
    kernel: NativeCudaMoeKernel,
) -> torch.Tensor | None:
    if kernel.version < 300 or z.dtype != torch.bfloat16 or n_steps < 1 or n_steps > 4:
        return None
    zc = z if z.is_contiguous() else z.contiguous()
    rank = int(zc.shape[-1])
    if rank > 128:
        return None
    n_rows = int(zc.numel() // rank)
    dst = torch.empty_like(zc)
    stream_ptr = torch.cuda.current_stream(zc.device).cuda_stream
    rc = int(
        kernel.lib.edama_cuda_rank_recurrent_bf16(
            ctypes.c_void_p(zc.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            n_rows,
            rank,
            n_steps,
            float(eps),
            ctypes.c_void_p(step_ptrs[0]),
            ctypes.c_void_p(step_ptrs[1]),
            ctypes.c_void_p(step_ptrs[2]),
            ctypes.c_void_p(step_ptrs[3]),
            ctypes.c_void_p(step_ptrs[4]),
            ctypes.c_void_p(step_ptrs[5]),
            ctypes.c_void_p(step_ptrs[6]),
            ctypes.c_void_p(step_ptrs[7]),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return dst if rc == 0 else None


def cuda_topk_router(
    hidden_states: torch.Tensor,
    weight_f32: torch.Tensor,
    bias_f32: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    kernel: NativeCudaMoeKernel,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if kernel.version < 300 or weight_f32.dtype != torch.float32:
        return None
    k_dim = int(hidden_states.shape[-1])
    n_rows = int(hidden_states.numel() // k_dim)
    e_dim = int(weight_f32.shape[0])
    if e_dim > 256 or top_k > 16:
        return None

    dev = hidden_states.device
    out_idx = torch.empty((n_rows, top_k), dtype=torch.int32, device=dev)
    out_w = torch.empty((n_rows, top_k), dtype=torch.float32, device=dev)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    bias_ptr = bias_f32.data_ptr() if (bias_f32 is not None and bias_f32.dtype == torch.float32) else 0

    if hidden_states.dtype == torch.bfloat16 and n_rows <= 32 and (k_dim & 3) == 0:
        xc = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        logits_ws = _get_aux_ws(dev, "router_logits", 32 * 256, torch.float32)
        rc = int(
            kernel.lib.edama_cuda_topk_router(
                ctypes.c_void_p(xc.data_ptr()),
                0,
                ctypes.c_void_p(weight_f32.data_ptr()),
                ctypes.c_void_p(bias_ptr),
                ctypes.c_void_p(logits_ws.data_ptr()),
                ctypes.c_void_p(out_idx.data_ptr()),
                ctypes.c_void_p(out_w.data_ptr()),
                n_rows,
                k_dim,
                e_dim,
                top_k,
                1 if norm_topk_prob else 0,
                float(routed_scaling_factor),
                ctypes.c_void_p(stream_ptr),
            )
        )
    else:
        logits = torch.nn.functional.linear(hidden_states.reshape(n_rows, k_dim).float(), weight_f32).contiguous()
        rc = int(
            kernel.lib.edama_cuda_topk_router(
                ctypes.c_void_p(logits.data_ptr()),
                1,
                ctypes.c_void_p(0),
                ctypes.c_void_p(bias_ptr),
                ctypes.c_void_p(0),
                ctypes.c_void_p(out_idx.data_ptr()),
                ctypes.c_void_p(out_w.data_ptr()),
                n_rows,
                k_dim,
                e_dim,
                top_k,
                1 if norm_topk_prob else 0,
                float(routed_scaling_factor),
                ctypes.c_void_p(stream_ptr),
            )
        )
    return (out_w, out_idx) if rc == 0 else None


def cuda_mamba2_step_bf16(
    projected_states: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    rec_state: torch.Tensor,
    A_log: torch.Tensor,
    D_param: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor,
    inter_dim: int,
    conv_dim: int,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    ssm_dim: int,
    norm_eps: float,
    kernel: NativeCudaMoeKernel,
    step_conv_out: torch.Tensor | None = None,
    step_rec_out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if (
        kernel.version < 300
        or projected_states.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
        or rec_state.dtype != torch.float32
        or ssm_dim != 128
    ):
        return None
    pc = projected_states if projected_states.is_contiguous() else projected_states.contiguous()
    t_dim = int(pc.shape[1]) if pc.ndim == 3 else int(pc.shape[0])
    p_stride = int(pc.shape[-1])
    dev = pc.device
    conv_ws = _get_aux_ws(dev, "mamba_conv_ws", max(16, t_dim) * conv_dim, torch.bfloat16)
    scan_ws = _get_aux_ws(dev, "mamba_scan_ws", max(16, t_dim) * inter_dim, torch.bfloat16)
    out = torch.empty((1, t_dim, inter_dim) if pc.ndim == 3 else (t_dim, inter_dim), dtype=torch.bfloat16, device=dev)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream

    cw = conv_weight if (conv_weight.dtype == torch.bfloat16 and conv_weight.is_contiguous()) else conv_weight.to(torch.bfloat16).contiguous()
    cb_t = None if conv_bias is None else (conv_bias if (conv_bias.dtype == torch.bfloat16 and conv_bias.is_contiguous()) else conv_bias.to(torch.bfloat16).contiguous())
    a_t = A_log if (A_log.dtype == torch.float32 and A_log.is_contiguous()) else A_log.float().contiguous()
    d_t = None if D_param is None else (D_param if (D_param.dtype == torch.float32 and D_param.is_contiguous()) else D_param.float().contiguous())
    dtb_t = None if dt_bias is None else (dt_bias if (dt_bias.dtype == torch.float32 and dt_bias.is_contiguous()) else dt_bias.float().contiguous())
    nw_t = norm_weight if (norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()) else norm_weight.to(torch.bfloat16).contiguous()

    cb_ptr = cb_t.data_ptr() if cb_t is not None else 0
    d_ptr = d_t.data_ptr() if d_t is not None else 0
    dtb_ptr = dtb_t.data_ptr() if dtb_t is not None else 0
    sc_ptr = step_conv_out.data_ptr() if step_conv_out is not None else 0
    sr_ptr = step_rec_out.data_ptr() if step_rec_out is not None else 0

    rc = int(
        kernel.lib.edama_cuda_mamba2_step_bf16(
            ctypes.c_void_p(pc.data_ptr()),
            p_stride,
            ctypes.c_void_p(conv_state.data_ptr()),
            ctypes.c_void_p(sc_ptr),
            ctypes.c_void_p(cw.data_ptr()),
            ctypes.c_void_p(cb_ptr),
            ctypes.c_void_p(rec_state.data_ptr()),
            ctypes.c_void_p(sr_ptr),
            ctypes.c_void_p(a_t.data_ptr()),
            ctypes.c_void_p(d_ptr),
            ctypes.c_void_p(dtb_ptr),
            ctypes.c_void_p(nw_t.data_ptr()),
            ctypes.c_void_p(conv_ws.data_ptr()),
            ctypes.c_void_p(scan_ws.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            t_dim,
            inter_dim,
            conv_dim,
            n_heads,
            head_dim,
            n_groups,
            ssm_dim,
            float(norm_eps),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return out if rc == 0 else None


def cuda_gqa_decode_bf16(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cur_pos_i32: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    max_cache_len: int,
    scale: float,
    advance_pos: int,
    kernel: NativeCudaMoeKernel,
) -> torch.Tensor | None:
    if kernel.version < 300 or head_dim != 128 or q.dtype != torch.bfloat16:
        return None
    qc = q if q.is_contiguous() else q.contiguous()
    kc = k_new if k_new.is_contiguous() else k_new.contiguous()
    vc = v_new if v_new.is_contiguous() else v_new.contiguous()
    t_dim = int(qc.shape[1]) if qc.ndim == 3 else int(qc.shape[0])
    out = torch.empty_like(qc)
    stream_ptr = torch.cuda.current_stream(qc.device).cuda_stream
    rc = int(
        kernel.lib.edama_cuda_gqa_decode_bf16(
            ctypes.c_void_p(qc.data_ptr()),
            ctypes.c_void_p(kc.data_ptr()),
            ctypes.c_void_p(vc.data_ptr()),
            ctypes.c_void_p(k_cache.data_ptr()),
            ctypes.c_void_p(v_cache.data_ptr()),
            ctypes.c_void_p(cur_pos_i32.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            t_dim,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_cache_len,
            float(scale),
            int(advance_pos),
            ctypes.c_void_p(stream_ptr),
        )
    )
    return out if rc == 0 else None
