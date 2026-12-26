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
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from edama_ft.compact_moe import Int4NemotronHExperts, dequantize_int4_per_group
from edama_ft.ternary_moe import TernaryNemotronHExperts, dequantize_ternary_q2
from edama_ft.w4a8_moe import W4A8NemotronHExperts
from edama_studio.cuda_moe import (
    cuda_moe_int4_forward,
    cuda_moe_ternary_forward,
    cuda_relu2_bf16,
    cuda_rmsnorm_bf16,
    cuda_rmsnorm_gated_bf16,
    cuda_topk_router,
    load_native_cuda_moe,
)

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
_PKG_CSRC_PATH = _PKG_DIR / "csrc" / "edama_cpu_moe.cpp"
_CSRC_PATH = _PKG_CSRC_PATH if _PKG_CSRC_PATH.is_file() else (_REPO_ROOT / "csrc" / "edama_cpu_moe.cpp")
_PREBUILT_DIR = _PKG_DIR / "prebuilt"
_RUST_DIR = _REPO_ROOT / "rust_cpu_moe"
_CACHE_DIR = Path.home() / ".cache" / "edama-studio"

_LOAD_LOCK = threading.Lock()
_CACHED_KERNEL: NativeCpuMoeKernel | None | bool = False
_AUTO_KERNEL = object()


@dataclass(frozen=True)
class NativeCpuMoeKernel:
    lib: ctypes.CDLL
    path: Path
    backend_name: str
    flags: int
    source_kind: str

    @property
    def has_openmp_or_pool(self) -> bool:
        return bool(self.flags & 1)

    @property
    def has_avx2_fma(self) -> bool:
        return bool(self.flags & 2)

    @property
    def has_avx512(self) -> bool:
        return bool(self.flags & 8)


def _bind_symbols(lib: ctypes.CDLL) -> tuple[str, int]:
    lib.edama_cpu_moe_backend_info.argtypes = []
    lib.edama_cpu_moe_backend_info.restype = ctypes.c_int32

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    lib.edama_cpu_moe_ternary_f32.argtypes = [
        c_f32_p, c_i32_p, c_f32_p,
        c_u8_p, c_u16_p, c_u8_p, c_u16_p,
        c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.edama_cpu_moe_ternary_f32.restype = None

    lib.edama_cpu_moe_int4_f32.argtypes = [
        c_f32_p, c_i32_p, c_f32_p,
        c_u8_p, c_u16_p, c_u8_p, c_u16_p,
        c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.edama_cpu_moe_int4_f32.restype = None

    flags = int(lib.edama_cpu_moe_backend_info())
    tags = []
    if flags & 4:
        tags.append("rust-cdylib")
    else:
        tags.append("cpp17")
    if flags & 8:
        tags.append("avx512")
    if flags & 2:
        tags.append("avx2+fma")
    if flags & 1:
        tags.append("multithread")
    return "+".join(tags), flags


def _lib_ext() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return ".dll"
    if sys_name == "darwin":
        return ".dylib"
    return ".so"


def _build_cpp_kernel() -> tuple[Path, str] | None:
    if not _CSRC_PATH.is_file():
        return None
    src_hash = hashlib.sha256(_CSRC_PATH.read_bytes()).hexdigest()[:12]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _CACHE_DIR / f"edama_cpu_moe_cpp_{src_hash}{_lib_ext()}"
    if out_path.is_file():
        return out_path, "cpp"

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is not None:
        cmd = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC"]
        machine = platform.machine().lower()
        if machine in ("x86_64", "amd64"):
            cmd.extend(["-march=native"])
        cmd.extend([str(_CSRC_PATH), "-o", str(out_path)])
        if platform.system().lower() != "windows":
            cmd.append("-pthread")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            fallback_cmd = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(_CSRC_PATH), "-o", str(out_path)]
            if platform.system().lower() != "windows":
                fallback_cmd.append("-pthread")
            res2 = subprocess.run(fallback_cmd, capture_output=True, text=True)
            if res2.returncode != 0:
                return None
        return out_path, "cpp"

    if platform.system().lower() == "windows":
        cl = shutil.which("cl")
        if cl is not None:
            for arch_flag in ("/arch:AVX512", "/arch:AVX2"):
                res = subprocess.run(
                    [cl, "/nologo", "/O2", "/std:c++17", arch_flag, "/EHsc", "/LD", str(_CSRC_PATH), f"/Fe:{out_path}"],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0 and out_path.is_file():
                    return out_path, "cpp"
    return None


def _load_prebuilt_windows_kernel() -> tuple[Path, str] | None:
    if platform.system().lower() != "windows":
        return None
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    dll_path = _PREBUILT_DIR / "edama_cpu_moe_win_amd64.dll"
    if not dll_path.is_file():
        return None
    sha_path = _PREBUILT_DIR / "edama_cpu_moe_win_amd64.sha256"
    cargo_toml = _RUST_DIR / "Cargo.toml"
    lib_rs = _RUST_DIR / "src" / "lib.rs"
    if cargo_toml.is_file() and lib_rs.is_file() and shutil.which("cargo") is not None and sha_path.is_file():
        cur_hash = hashlib.sha256(cargo_toml.read_bytes() + lib_rs.read_bytes()).hexdigest()[:12]
        if sha_path.read_text(encoding="utf-8").strip() != cur_hash:
            return None
    return dll_path, "rust-prebuilt"


def _build_rust_kernel() -> tuple[Path, str] | None:
    cargo_toml = _RUST_DIR / "Cargo.toml"
    lib_rs = _RUST_DIR / "src" / "lib.rs"
    if not cargo_toml.is_file() or not lib_rs.is_file():
        return None
    cargo = shutil.which("cargo")
    if cargo is None:
        return None
    src_hash = hashlib.sha256(cargo_toml.read_bytes() + lib_rs.read_bytes()).hexdigest()[:12]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ext = _lib_ext()
    out_path = _CACHE_DIR / f"edama_cpu_moe_rs_{src_hash}{ext}"
    if out_path.is_file():
        return out_path, "rust"

    env = os.environ.copy()
    env.setdefault("RUSTFLAGS", "-C target-cpu=native")
    res = subprocess.run(
        [cargo, "build", "--release", "--offline"],
        cwd=str(_RUST_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        res = subprocess.run(
            [cargo, "build", "--release"],
            cwd=str(_RUST_DIR),
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return None

    release_dir = _RUST_DIR / "target" / "release"
    candidates = [
        release_dir / f"edama_cpu_moe{ext}",
        release_dir / f"libedama_cpu_moe{ext}",
    ]
    for cand in candidates:
        if cand.is_file():
            shutil.copy2(cand, out_path)
            return out_path, "rust"
    return None


def load_native_cpu_moe(force_rebuild: bool = False) -> NativeCpuMoeKernel | None:
    global _CACHED_KERNEL
    with _LOAD_LOCK:
        if not force_rebuild and _CACHED_KERNEL is not False:
            return _CACHED_KERNEL if isinstance(_CACHED_KERNEL, NativeCpuMoeKernel) else None

        prefer = os.environ.get("EDAMA_CPU_MOE_BACKEND", "auto").strip().lower()
        if prefer == "pytorch":
            _CACHED_KERNEL = None
            return None

        if prefer == "rust":
            builders = [_load_prebuilt_windows_kernel, _build_rust_kernel, _build_cpp_kernel]
        elif prefer == "cpp":
            builders = [_build_cpp_kernel, _load_prebuilt_windows_kernel, _build_rust_kernel]
        else:
            builders = [_build_cpp_kernel, _load_prebuilt_windows_kernel, _build_rust_kernel]
        for builder in builders:
            try:
                built = builder()
            except Exception:
                built = None
            if built is None:
                continue
            lib_path, source_kind = built
            try:
                lib = ctypes.CDLL(str(lib_path))
                backend_name, flags = _bind_symbols(lib)
                kernel = NativeCpuMoeKernel(
                    lib=lib,
                    path=lib_path,
                    backend_name=backend_name,
                    flags=flags,
                    source_kind=source_kind,
                )
                _CACHED_KERNEL = kernel
                return kernel
            except OSError:
                continue

        print(
            "[cpu-moe] no native compiler found (g++/clang++/cargo); using PyTorch fallback. "
            "Install build-essential python3-dev on Ubuntu/WSL2 or Rust on Windows for native SIMD speed.",
            flush=True,
        )
        _CACHED_KERNEL = None
        return None


def _ptr_f32(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))


def _ptr_i32(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int32))


def _ptr_u8(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint8))


def _ptr_u16(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint16))


def _pytorch_ternary_cpu_fallback(
    x_cpu: torch.Tensor,
    top_k_idx_cpu: torch.Tensor,
    top_k_w_cpu: torch.Tensor,
    up_q2: torch.Tensor,
    up_scales: torch.Tensor,
    down_q2: torch.Tensor,
    down_scales: torch.Tensor,
    act_fn,
) -> torch.Tensor:
    out = torch.zeros_like(x_cpu, dtype=torch.float32)
    num_e = up_q2.shape[0]
    active_experts = [int(e) for e in torch.unique(top_k_idx_cpu).tolist() if 0 <= int(e) < num_e]
    for e_idx in active_experts:
        pos_tok, pos_k = torch.where(top_k_idx_cpu == e_idx)
        if pos_tok.numel() == 0:
            continue
        x_e = x_cpu[pos_tok].float()
        w_up = dequantize_ternary_q2(up_q2[e_idx], up_scales[e_idx], torch.device("cpu"), torch.float32)
        h = act_fn(F.linear(x_e, w_up))
        w_dn = dequantize_ternary_q2(down_q2[e_idx], down_scales[e_idx], torch.device("cpu"), torch.float32)
        y = F.linear(h, w_dn)
        out.index_add_(0, pos_tok, y * top_k_w_cpu[pos_tok, pos_k, None].float())
    return out


def _pytorch_int4_cpu_fallback(
    x_cpu: torch.Tensor,
    top_k_idx_cpu: torch.Tensor,
    top_k_w_cpu: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    act_fn,
    is_w4a8: bool,
) -> torch.Tensor:
    out = torch.zeros_like(x_cpu, dtype=torch.float32)
    num_e = up_packed.shape[0]
    active_experts = [int(e) for e in torch.unique(top_k_idx_cpu).tolist() if 0 <= int(e) < num_e]
    for e_idx in active_experts:
        pos_tok, pos_k = torch.where(top_k_idx_cpu == e_idx)
        if pos_tok.numel() == 0:
            continue
        x_e = x_cpu[pos_tok].float()
        if is_w4a8:
            sx = (x_e.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            x_e = torch.round(x_e / sx).clamp(-127.0, 127.0) * sx
        w_up = dequantize_int4_per_group(up_packed[e_idx], up_scales[e_idx], torch.device("cpu"), torch.float32)
        h = act_fn(F.linear(x_e, w_up))
        if is_w4a8:
            sh = (h.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            h = torch.round(h / sh).clamp(-127.0, 127.0) * sh
        w_dn = dequantize_int4_per_group(down_packed[e_idx], down_scales[e_idx], torch.device("cpu"), torch.float32)
        y = F.linear(h, w_dn)
        out.index_add_(0, pos_tok, y * top_k_w_cpu[pos_tok, pos_k, None].float())
    return out


_PIN_LOCK = threading.Lock()
_PIN_STAGING: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _stage_to_cpu_pinned(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(top_k_index.shape[1])
    if hidden_states.device.type != "cuda" or t_dim > 32:
        x_cpu = hidden_states.detach().to(device="cpu", dtype=torch.float32).contiguous()
        idx_cpu = top_k_index.detach().to(device="cpu", dtype=torch.int32).contiguous()
        w_cpu = top_k_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()
        out_cpu = torch.empty((t_dim, k_dim), dtype=torch.float32, device="cpu")
        return x_cpu, idx_cpu, w_cpu, out_cpu

    key = (t_dim, k_dim, top_k)
    with _PIN_LOCK:
        bufs = _PIN_STAGING.get(key)
        if bufs is None:
            bufs = (
                torch.empty((t_dim, k_dim), dtype=torch.float32, device="cpu", pin_memory=True),
                torch.empty((t_dim, top_k), dtype=torch.int32, device="cpu", pin_memory=True),
                torch.empty((t_dim, top_k), dtype=torch.float32, device="cpu", pin_memory=True),
                torch.empty((t_dim, k_dim), dtype=torch.float32, device="cpu", pin_memory=True),
            )
            _PIN_STAGING[key] = bufs
        x_pin, idx_pin, w_pin, out_pin = bufs

    x_pin.copy_(hidden_states.detach(), non_blocking=True)
    idx_pin.copy_(top_k_index.detach(), non_blocking=True)
    w_pin.copy_(top_k_weights.detach(), non_blocking=False)
    return x_pin, idx_pin, w_pin, out_pin


def cpu_moe_ternary_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_q2: torch.Tensor,
    up_scales: torch.Tensor,
    down_q2: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    act_fn,
    num_threads: int | None = None,
    kernel: NativeCpuMoeKernel | None | object = _AUTO_KERNEL,
) -> torch.Tensor:
    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if t_dim == 0:
        return torch.zeros_like(hidden_states)
    e_dim, m_dim = int(up_q2.shape[0]), int(up_q2.shape[1])
    top_k = int(top_k_index.shape[1])

    kern = load_native_cpu_moe() if kernel is _AUTO_KERNEL else kernel
    x_cpu, idx_cpu, w_cpu, out_cpu = _stage_to_cpu_pinned(hidden_states, top_k_index, top_k_weights)
    if kern is not None and k_dim % 64 == 0 and m_dim % 64 == 0:
        kern.lib.edama_cpu_moe_ternary_f32(
            _ptr_f32(x_cpu),
            _ptr_i32(idx_cpu),
            _ptr_f32(w_cpu),
            _ptr_u8(up_q2),
            _ptr_u16(up_scales),
            _ptr_u8(down_q2),
            _ptr_u16(down_scales),
            _ptr_f32(out_cpu),
            t_dim,
            k_dim,
            m_dim,
            e_dim,
            top_k,
            1 if is_relu2 else 0,
            int(num_threads or 0),
        )
    else:
        out_cpu = _pytorch_ternary_cpu_fallback(
            x_cpu, idx_cpu.long(), w_cpu, up_q2, up_scales, down_q2, down_scales, act_fn
        )

    return out_cpu.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=False)


def cpu_moe_int4_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    is_w4a8: bool,
    act_fn,
    num_threads: int | None = None,
    kernel: NativeCpuMoeKernel | None | object = _AUTO_KERNEL,
) -> torch.Tensor:
    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if t_dim == 0:
        return torch.zeros_like(hidden_states)
    e_dim, m_dim = int(up_packed.shape[0]), int(up_packed.shape[1])
    top_k = int(top_k_index.shape[1])

    kern = load_native_cpu_moe() if kernel is _AUTO_KERNEL else kernel
    x_cpu, idx_cpu, w_cpu, out_cpu = _stage_to_cpu_pinned(hidden_states, top_k_index, top_k_weights)
    if kern is not None and k_dim % 64 == 0 and m_dim % 64 == 0:
        kern.lib.edama_cpu_moe_int4_f32(
            _ptr_f32(x_cpu),
            _ptr_i32(idx_cpu),
            _ptr_f32(w_cpu),
            _ptr_u8(up_packed),
            _ptr_u16(up_scales),
            _ptr_u8(down_packed),
            _ptr_u16(down_scales),
            _ptr_f32(out_cpu),
            t_dim,
            k_dim,
            m_dim,
            e_dim,
            top_k,
            1 if is_relu2 else 0,
            1 if is_w4a8 else 0,
            int(num_threads or 0),
        )
    else:
        out_cpu = _pytorch_int4_cpu_fallback(
            x_cpu, idx_cpu.long(), w_cpu, up_packed, up_scales, down_packed, down_scales, act_fn, is_w4a8
        )

    return out_cpu.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=False)


def install_hybrid_cpu_moe_patches(
    model: nn.Module,
    num_threads: int | None = None,
    max_cpu_batch_tokens: int = 16,
    max_cuda_batch_tokens: int = 256,
) -> dict[str, Any]:
    """Route GPU-resident and CPU-offloaded MoE inference through zero-sync CUDA & SIMD kernels."""
    kernel = load_native_cpu_moe()
    cuda_kernel = load_native_cuda_moe()
    patched_layers = 0
    patched_gpu_layers = 0
    gpu_layers = 0
    cpu_layers = 0
    layer_residency: dict[str, str] = {}

    for name, mod in model.named_modules():
        if not isinstance(mod, (TernaryNemotronHExperts, W4A8NemotronHExperts, Int4NemotronHExperts)):
            continue
        is_cpu = False
        if isinstance(mod, TernaryNemotronHExperts):
            is_cpu = mod.up_q2.device.type == "cpu"
        else:
            is_cpu = mod.up_packed.device.type == "cpu"
        if not is_cpu:
            gpu_layers += 1
            layer_residency[name] = "gpu"
            if cuda_kernel is None:
                continue
            if getattr(mod, "_edama_hybrid_patched", False):
                patched_gpu_layers += 1
                continue
            orig_forward = mod.forward
            mod._edama_orig_forward = orig_forward
            mod._edama_hybrid_patched = True

            if isinstance(mod, TernaryNemotronHExperts):
                def _make_gpu_ternary_fwd(experts: TernaryNemotronHExperts, orig_fn):
                    def _gpu_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                        t_dim = int(hidden_states.shape[0])
                        training_grad = torch.is_grad_enabled() and hidden_states.requires_grad
                        if (
                            not training_grad
                            and hidden_states.device.type == "cuda"
                            and experts.up_q2.device.type == "cuda"
                            and t_dim <= max_cuda_batch_tokens
                        ):
                            out = cuda_moe_ternary_forward(
                                hidden_states,
                                top_k_index,
                                top_k_weights,
                                experts.up_q2,
                                experts.up_scales,
                                experts.down_q2,
                                experts.down_scales,
                                is_relu2=experts._is_relu2,
                                kernel=cuda_kernel,
                            )
                            if out is not None:
                                return out
                        return orig_fn(hidden_states, top_k_index.long(), top_k_weights)
                    return _gpu_fwd
                mod.forward = _make_gpu_ternary_fwd(mod, orig_forward)
            else:
                is_w4a8_mod = isinstance(mod, W4A8NemotronHExperts)
                act_str = (str(mod.act_fn) + " " + type(mod.act_fn).__name__).lower()
                is_relu2_mod = ("relu" in act_str and ("2" in act_str or "squared" in act_str))
                def _make_gpu_int4_fwd(experts: Int4NemotronHExperts | W4A8NemotronHExperts, orig_fn, w4a8_flag: bool, relu2_flag: bool):
                    def _gpu_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                        t_dim = int(hidden_states.shape[0])
                        training_grad = torch.is_grad_enabled() and hidden_states.requires_grad
                        if (
                            not training_grad
                            and hidden_states.device.type == "cuda"
                            and experts.up_packed.device.type == "cuda"
                            and experts.g_up == 64
                            and experts.g_down == 64
                            and t_dim <= max_cuda_batch_tokens
                        ):
                            out = cuda_moe_int4_forward(
                                hidden_states,
                                top_k_index,
                                top_k_weights,
                                experts.up_packed,
                                experts.up_scales,
                                experts.down_packed,
                                experts.down_scales,
                                is_relu2=relu2_flag,
                                is_w4a8=w4a8_flag,
                                kernel=cuda_kernel,
                            )
                            if out is not None:
                                return out
                        return orig_fn(hidden_states, top_k_index.long(), top_k_weights)
                    return _gpu_fwd
                mod.forward = _make_gpu_int4_fwd(mod, orig_forward, is_w4a8_mod, is_relu2_mod)
            patched_gpu_layers += 1
            continue
        cpu_layers += 1
        if kernel is not None:
            layer_residency[name] = "cpu_simd"
        elif getattr(mod, "is_pinned", False) or torch.cuda.is_available():
            layer_residency[name] = "cpu_pinned_gpu_bmm"
        else:
            layer_residency[name] = "cpu_pytorch"
        if getattr(mod, "_edama_hybrid_patched", False):
            patched_layers += 1
            continue

        orig_forward = mod.forward
        mod._edama_orig_forward = orig_forward
        mod._edama_hybrid_patched = True

        if isinstance(mod, TernaryNemotronHExperts):
            def _make_ternary_fwd(experts: TernaryNemotronHExperts, orig_fn):
                def _hybrid_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                    t_dim = int(hidden_states.shape[0])
                    training_grad = torch.is_grad_enabled() and hidden_states.requires_grad
                    use_cpu_kernel = (
                        not training_grad
                        and experts.up_q2.device.type == "cpu"
                        and (
                            hidden_states.device.type == "cpu"
                            or (kernel is not None and t_dim <= max_cpu_batch_tokens)
                        )
                    )
                    if not use_cpu_kernel:
                        return orig_fn(hidden_states, top_k_index.long(), top_k_weights)
                    return cpu_moe_ternary_forward(
                        hidden_states,
                        top_k_index,
                        top_k_weights,
                        experts.up_q2,
                        experts.up_scales,
                        experts.down_q2,
                        experts.down_scales,
                        is_relu2=experts._is_relu2,
                        act_fn=experts.act_fn,
                        num_threads=num_threads,
                        kernel=kernel,
                    )
                return _hybrid_fwd
            mod.forward = _make_ternary_fwd(mod, orig_forward)
        else:
            is_w4a8_mod = isinstance(mod, W4A8NemotronHExperts)
            def _make_int4_fwd(experts: Int4NemotronHExperts | W4A8NemotronHExperts, orig_fn, w4a8_flag: bool):
                def _hybrid_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                    t_dim = int(hidden_states.shape[0])
                    training_grad = torch.is_grad_enabled() and hidden_states.requires_grad
                    use_cpu_kernel = (
                        not training_grad
                        and experts.up_packed.device.type == "cpu"
                        and (
                            hidden_states.device.type == "cpu"
                            or (kernel is not None and t_dim <= max_cpu_batch_tokens)
                        )
                    )
                    if not use_cpu_kernel:
                        return orig_fn(hidden_states, top_k_index.long(), top_k_weights)
                    act_name = (str(experts.act_fn) + " " + type(experts.act_fn).__name__).lower()
                    is_relu2 = ("relu" in act_name and ("2" in act_name or "squared" in act_name))
                    return cpu_moe_int4_forward(
                        hidden_states,
                        top_k_index,
                        top_k_weights,
                        experts.up_packed,
                        experts.up_scales,
                        experts.down_packed,
                        experts.down_scales,
                        is_relu2=is_relu2,
                        is_w4a8=w4a8_flag,
                        act_fn=experts.act_fn,
                        num_threads=num_threads,
                        kernel=kernel,
                    )
                return _hybrid_fwd
            mod.forward = _make_int4_fwd(mod, orig_forward, is_w4a8_mod)

        patched_layers += 1

    patched_fused_ops = 0
    if cuda_kernel is not None and cuda_kernel.version >= 300:
        i32_ok_routers = {
            id(getattr(m, "gate", None))
            for m in model.modules()
            if isinstance(getattr(m, "experts", None), (TernaryNemotronHExperts, Int4NemotronHExperts, W4A8NemotronHExperts))
        }
        for mod in model.modules():
            if getattr(mod, "_edama_hybrid_patched", False):
                continue
            cls_name = mod.__class__.__name__
            if cls_name == "NemotronHRMSNorm":
                orig_rn = mod.forward
                mod._edama_orig_forward = orig_rn
                mod._edama_hybrid_patched = True

                def _make_rn_fwd(m_rn: nn.Module, fb):
                    eps_v = float(getattr(m_rn, "variance_epsilon", 1e-5))

                    def _rn_fwd(hidden_states: torch.Tensor):
                        if (
                            not m_rn.training
                            and not torch.is_grad_enabled()
                            and hidden_states.is_cuda
                            and hidden_states.dtype == torch.bfloat16
                            and m_rn.weight.dtype == torch.bfloat16
                        ):
                            out = cuda_rmsnorm_bf16(hidden_states, m_rn.weight, eps_v, cuda_kernel)
                            if out is not None:
                                return out
                        return fb(hidden_states)

                    return _rn_fwd

                mod.forward = _make_rn_fwd(mod, orig_rn)
                patched_fused_ops += 1
            elif cls_name == "NemotronHRMSNormGated":
                orig_grn = mod.forward
                mod._edama_orig_forward = orig_grn
                mod._edama_hybrid_patched = True

                def _make_grn_fwd(m_grn: nn.Module, fb):
                    eps_v = float(getattr(m_grn, "variance_epsilon", 1e-5))
                    gs_v = int(getattr(m_grn, "group_size", 512))

                    def _grn_fwd(hidden_states: torch.Tensor, gate: torch.Tensor | None = None):
                        if (
                            not m_grn.training
                            and not torch.is_grad_enabled()
                            and hidden_states.is_cuda
                            and hidden_states.dtype == torch.bfloat16
                            and m_grn.weight.dtype == torch.bfloat16
                        ):
                            out = cuda_rmsnorm_gated_bf16(hidden_states, gate, m_grn.weight, gs_v, eps_v, cuda_kernel)
                            if out is not None:
                                return out
                        return fb(hidden_states, gate)

                    return _grn_fwd

                mod.forward = _make_grn_fwd(mod, orig_grn)
                patched_fused_ops += 1
            elif cls_name == "NemotronHTopkRouter" and int(getattr(mod, "num_group", 0)) == 1 and int(getattr(mod, "topk_group", 0)) == 1:
                orig_rt = mod.forward
                mod._edama_orig_forward = orig_rt
                mod._edama_hybrid_patched = True
                allow_i32_idx = id(mod) in i32_ok_routers

                def _make_rt_fwd(m_rt: nn.Module, fb, emit_i32: bool):
                    tk = int(m_rt.top_k)
                    np_flag = bool(m_rt.norm_topk_prob)
                    rsf = float(m_rt.routed_scaling_factor)

                    def _rt_fwd(hidden_states: torch.Tensor):
                        if (
                            not m_rt.training
                            and not torch.is_grad_enabled()
                            and hidden_states.is_cuda
                            and m_rt.weight.dtype == torch.float32
                        ):
                            res = cuda_topk_router(
                                hidden_states,
                                m_rt.weight,
                                m_rt.e_score_correction_bias,
                                tk,
                                np_flag,
                                rsf,
                                cuda_kernel,
                            )
                            if res is not None:
                                topk_w, topk_idx = res
                                return None, topk_w, (topk_idx if emit_i32 else topk_idx.long())
                        return fb(hidden_states)

                    return _rt_fwd

                mod.forward = _make_rt_fwd(mod, orig_rt, allow_i32_idx)
                patched_fused_ops += 1
            elif cls_name == "NemotronHMLP":
                act_s = (str(getattr(mod, "act_fn", "")) + " " + type(getattr(mod, "act_fn", None)).__name__).lower()
                if "relu" in act_s and ("2" in act_s or "squared" in act_s):
                    orig_mlp = mod.forward
                    mod._edama_orig_forward = orig_mlp
                    mod._edama_hybrid_patched = True

                    def _make_mlp_fwd(m_mlp: nn.Module, fb):
                        def _mlp_fwd(x: torch.Tensor):
                            if not m_mlp.training and not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16:
                                u = m_mlp.up_proj(x)
                                a = cuda_relu2_bf16(u, cuda_kernel)
                                if a is not None:
                                    return m_mlp.down_proj(a)
                            return fb(x)

                        return _mlp_fwd

                    mod.forward = _make_mlp_fwd(mod, orig_mlp)
                    patched_fused_ops += 1

        if hasattr(model, "generate") and not getattr(model, "_edama_fast_gen_patched", False):
            from edama_studio.fast_decode import fast_generate

            orig_gen = model.generate
            model._edama_orig_generate = orig_gen
            model._edama_fast_gen_patched = True

            def _wrapped_generate(*g_args, **g_kwargs):
                return fast_generate(model, orig_gen, *g_args, **g_kwargs)

            model.generate = _wrapped_generate

    if kernel is not None:
        backend_label = kernel.backend_name
    elif torch.cuda.is_available():
        backend_label = "pytorch_gpu_bmm_fallback"
    else:
        backend_label = "pytorch_fallback"

    return {
        "backend": backend_label,
        "kernel_path": str(kernel.path) if kernel is not None else None,
        "gpu_backend": f"cuda_fused_v{cuda_kernel.version}" if cuda_kernel is not None else "pytorch_fallback",
        "gpu_kernel_path": str(cuda_kernel.path) if cuda_kernel is not None else None,
        "has_avx512": bool(kernel.has_avx512) if kernel is not None else False,
        "has_avx2_fma": bool(kernel.has_avx2_fma) if kernel is not None else False,
        "has_multithread": bool(kernel.has_openmp_or_pool) if kernel is not None else False,
        "max_cpu_batch_tokens": max_cpu_batch_tokens,
        "max_cuda_batch_tokens": max_cuda_batch_tokens,
        "gpu_moe_layers": gpu_layers,
        "cpu_moe_layers": cpu_layers,
        "patched_gpu_layers": patched_gpu_layers,
        "patched_cpu_layers": patched_layers,
        "patched_fused_ops": patched_fused_ops,
        "fast_cuda_graph_decode": bool(cuda_kernel is not None and cuda_kernel.version >= 300),
        "layer_residency": layer_residency,
    }


def remove_hybrid_cpu_moe_patches(model: nn.Module) -> None:
    if getattr(model, "_edama_fast_gen_patched", False) and hasattr(model, "_edama_orig_generate"):
        model.generate = model._edama_orig_generate
        delattr(model, "_edama_orig_generate")
        model._edama_fast_gen_patched = False
    for mod in model.modules():
        if hasattr(mod, "_edama_static_runner"):
            delattr(mod, "_edama_static_runner")
        if getattr(mod, "_edama_hybrid_patched", False) and hasattr(mod, "_edama_orig_forward"):
            mod.forward = mod._edama_orig_forward
            delattr(mod, "_edama_orig_forward")
            mod._edama_hybrid_patched = False
