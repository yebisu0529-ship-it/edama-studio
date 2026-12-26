from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.activations import ACT2FN

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _iter_safetensors_sequential(shard_path: Path):
    # Sort tensors by physical file offset and read sequentially via a 16 MiB buffer to avoid 4 KB 9P mmap faults and HDD seeks.
    with shard_path.open("rb", buffering=16 * 1024 * 1024) as fh:
        header_size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_size).decode("utf-8"))
        data_base = 8 + header_size
        items = [
            (k, meta)
            for k, meta in header.items()
            if k != "__metadata__" and not k.startswith("mtp.")
        ]
        items.sort(key=lambda kv: int(kv[1]["data_offsets"][0]))
        cur_pos = data_base
        for key, meta in items:
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            target_pos = data_base + start
            if target_pos != cur_pos:
                fh.seek(target_pos)
                cur_pos = target_pos
            nbytes = end - start
            dt = _SAFETENSORS_DTYPES[meta["dtype"]]
            shape = tuple(int(d) for d in meta["shape"])
            if nbytes == 0:
                yield key, torch.empty(shape, dtype=dt)
                continue
            buf = bytearray(nbytes)
            view = memoryview(buf)
            read_so_far = 0
            while read_so_far < nbytes:
                chunk = fh.readinto(view[read_so_far:])
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {key} from {shard_path}")
                read_so_far += chunk
            cur_pos += nbytes
            yield key, torch.frombuffer(buf, dtype=dt).reshape(shape)

EXPERT_SINGLE_RE = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mixer\.experts\.(?P<expert>\d+)\.(?P<proj>up_proj|down_proj)\.weight$"
)
EXPERT_PACKED_RE = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mixer\.experts\.(?P<proj>up_proj|down_proj)$"
)
FP32_STRICT_SUFFIXES = (
    "mixer.gate.weight",
    "mixer.gate.e_score_correction_bias",
)


def effective_group_size(in_dim: int, group_size: int = 64) -> int:
    g = math.gcd(in_dim, group_size)
    if g < 2 or g % 2 != 0:
        raise ValueError(
            f"Cannot pack INT4 symmetrically for in_dim={in_dim} with group_size={group_size} (gcd={g})."
        )
    return g


def quantize_int4_batch_per_group(
    weight_3d: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight_3d.ndim != 3:
        raise ValueError(f"Expected 3D expert batch, got shape {tuple(weight_3d.shape)}")
    batch_e, out_dim, in_dim = weight_3d.shape
    g = effective_group_size(in_dim, group_size)
    n_groups = in_dim // g
    w = weight_3d.float().reshape(batch_e, out_dim, n_groups, g)
    amax = w.abs().amax(dim=-1)
    scale = (amax / 7.0).clamp(min=1e-8)
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int16) + 8
    u = q.to(torch.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()
    return packed, scale.to(torch.bfloat16).contiguous()


def quantize_int4_per_group(
    weight_2d: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight_2d.ndim != 2:
        raise ValueError(f"Expected 2D expert matrix, got shape {tuple(weight_2d.shape)}")
    out_dim, in_dim = weight_2d.shape
    g = effective_group_size(in_dim, group_size)
    n_groups = in_dim // g
    w = weight_2d.float().reshape(out_dim, n_groups, g)
    amax = w.abs().amax(dim=-1)
    scale = (amax / 7.0).clamp(min=1e-8)
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int16) + 8
    u = q.to(torch.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()
    return packed, scale.to(torch.bfloat16).contiguous()


def dequantize_int4_per_group(
    packed: torch.Tensor,
    scale: torch.Tensor,
    target_device: torch.device,
    target_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    p = packed.to(device=target_device, non_blocking=True)
    s = scale.to(device=target_device, dtype=target_dtype, non_blocking=True)
    low = (p & 0x0F).to(target_dtype) - 8.0
    high = ((p >> 4) & 0x0F).to(target_dtype) - 8.0
    unpacked = torch.stack((low, high), dim=-1).reshape(p.shape[0], p.shape[1], p.shape[2] * 2)
    return (unpacked * s.unsqueeze(-1)).reshape(p.shape[0], -1)


class _Int4ExpertMLPFn(torch.autograd.Function):
    # Re-dequantize per expert in backward so autograd never retains ~52 GiB of BF16 expert matrices.
    @staticmethod
    def forward(
        ctx,
        current_state: torch.Tensor,
        up_packed_e: torch.Tensor,
        up_scale_e: torch.Tensor,
        down_packed_e: torch.Tensor,
        down_scale_e: torch.Tensor,
        act_fn,
    ) -> torch.Tensor:
        dev = current_state.device
        dt = current_state.dtype
        w_up = dequantize_int4_per_group(up_packed_e, up_scale_e, dev, target_dtype=dt)
        h = act_fn(F.linear(current_state, w_up))
        del w_up
        w_down = dequantize_int4_per_group(down_packed_e, down_scale_e, dev, target_dtype=dt)
        out = F.linear(h, w_down)
        del w_down, h
        ctx.save_for_backward(current_state, up_packed_e, up_scale_e, down_packed_e, down_scale_e)
        ctx.act_fn = act_fn
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        current_state, up_packed_e, up_scale_e, down_packed_e, down_scale_e = ctx.saved_tensors
        dev = current_state.device
        dt = current_state.dtype
        w_up = dequantize_int4_per_group(up_packed_e, up_scale_e, dev, target_dtype=dt)
        w_down = dequantize_int4_per_group(down_packed_e, down_scale_e, dev, target_dtype=dt)
        with torch.enable_grad():
            x = current_state.detach().requires_grad_(True)
            y = F.linear(ctx.act_fn(F.linear(x, w_up)), w_down)
            (grad_x,) = torch.autograd.grad(y, x, grad_out.to(dtype=y.dtype))
        del w_up, w_down, y
        return grad_x, None, None, None, None, None


class Int4NemotronHExperts(nn.Module):
    # Deliberately avoid attribute/submodule names 'up_proj'/'down_proj' so PEFT only adapts shared_experts.
    def __init__(
        self,
        config,
        group_size: int = 64,
        storage_device: torch.device | str = "cpu",
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = int(config.n_routed_experts)
        self.input_dim = int(config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        self.act_fn = ACT2FN[config.mlp_hidden_act]
        self.group_size = int(group_size)
        self.g_up = effective_group_size(self.input_dim, self.group_size)
        self.g_down = effective_group_size(self.intermediate_dim, self.group_size)

        dev = torch.device(storage_device)
        use_pin = bool(pin_memory and dev.type == "cpu" and torch.cuda.is_available())

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            t = torch.empty(shape, dtype=dtype, device=dev)
            return t.pin_memory() if use_pin else t

        n_up_groups = self.input_dim // self.g_up
        n_down_groups = self.intermediate_dim // self.g_down
        self.register_buffer(
            "up_packed",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups, self.g_up // 2), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "up_scales",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups), torch.bfloat16),
            persistent=True,
        )
        self.register_buffer(
            "down_packed",
            _alloc((self.num_experts, self.input_dim, n_down_groups, self.g_down // 2), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "down_scales",
            _alloc((self.num_experts, self.input_dim, n_down_groups), torch.bfloat16),
            persistent=True,
        )
        self.storage_device_str = str(dev)
        self.is_pinned = use_pin

    @torch.no_grad()
    def load_expert_weight(
        self,
        expert_idx: int,
        proj_name: str,
        weight_2d: torch.Tensor,
        quant_device: torch.device,
    ) -> None:
        packed, scale = quantize_int4_per_group(
            weight_2d.to(device=quant_device, dtype=torch.float32),
            group_size=self.group_size,
        )
        if proj_name == "up_proj":
            self.up_packed[expert_idx].copy_(packed)
            self.up_scales[expert_idx].copy_(scale)
        elif proj_name == "down_proj":
            self.down_packed[expert_idx].copy_(packed)
            self.down_scales[expert_idx].copy_(scale)
        else:
            raise ValueError(f"Unsupported expert projection name: {proj_name!r}")

    @torch.no_grad()
    def load_expert_batch(
        self,
        expert_indices: list[int],
        proj_name: str,
        weights_3d: torch.Tensor,
        quant_device: torch.device,
    ) -> None:
        packed, scale = quantize_int4_batch_per_group(
            weights_3d.to(device=quant_device, dtype=torch.float32),
            group_size=self.group_size,
        )
        dst_p = self.up_packed if proj_name == "up_proj" else self.down_packed
        dst_s = self.up_scales if proj_name == "up_proj" else self.down_scales
        if len(expert_indices) == dst_p.shape[0] and expert_indices == list(range(dst_p.shape[0])):
            dst_p.copy_(packed)
            dst_s.copy_(scale)
        else:
            packed_dev = packed.to(dst_p.device)
            scale_dev = scale.to(dst_s.device)
            for i, e_idx in enumerate(expert_indices):
                dst_p[e_idx].copy_(packed_dev[i])
                dst_s[e_idx].copy_(scale_dev[i])

    def storage_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.up_packed, self.up_scales, self.down_packed, self.down_scales)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for hit in expert_hit:
            e_idx = int(hit[0].item())
            if e_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e_idx])
            current_state = hidden_states[token_idx]
            expert_out = _Int4ExpertMLPFn.apply(
                current_state,
                self.up_packed[e_idx],
                self.up_scales[e_idx],
                self.down_packed[e_idx],
                self.down_scales[e_idx],
                self.act_fn,
            )
            weighted = expert_out * top_k_weights[token_idx, top_k_pos, None].to(expert_out.dtype)
            final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))

        return final_hidden_states


def _resolve_model_dir(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.is_dir():
        return path
    return Path(snapshot_download(repo_id=model_name_or_path, repo_type="model"))


def _list_checkpoint_shards(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if index_path.is_file():
        wm: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return [model_dir / name for name in sorted(set(wm.values()))]
    if single_path.is_file():
        return [single_path]
    raise FileNotFoundError(f"No model.safetensors or index found in {model_dir}")


def _set_nested_tensor(
    root: nn.Module,
    key: str,
    tensor: torch.Tensor,
    target_device: torch.device,
) -> None:
    parts = key.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    attr = parts[-1]
    keep_fp32 = any(key.endswith(suffix) for suffix in FP32_STRICT_SUFFIXES)
    dst_dtype = torch.float32 if keep_fp32 else torch.bfloat16
    materialized = tensor.to(device=target_device, dtype=dst_dtype).contiguous()
    if attr in parent._parameters:
        existing = parent._parameters[attr]
        req_grad = False if existing is None else existing.requires_grad
        param = nn.Parameter(materialized, requires_grad=req_grad)
        param._is_hf_initialized = True
        parent._parameters[attr] = param
    elif attr in parent._buffers:
        parent._buffers[attr] = materialized
    else:
        raise KeyError(f"Unexpected non-expert key not present on meta model: {key}")


def _estimate_per_moe_layer_bytes(config, group_size: int) -> int:
    num_e = int(config.n_routed_experts)
    in_dim = int(config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size)
    inter_dim = int(config.moe_intermediate_size)
    g_up = effective_group_size(in_dim, group_size)
    g_down = effective_group_size(inter_dim, group_size)
    up_packed = num_e * inter_dim * (in_dim // 2)
    up_scales = num_e * inter_dim * (in_dim // g_up) * 2
    down_packed = num_e * in_dim * (inter_dim // 2)
    down_scales = num_e * in_dim * (inter_dim // g_down) * 2
    return up_packed + up_scales + down_packed + down_scales


def _estimate_non_expert_bytes(model: nn.Module) -> int:
    total = 0
    seen_ptrs: set[int] = set()
    for name, p in model.named_parameters():
        if ".mixer.experts." in name:
            continue
        if id(p) in seen_ptrs:
            continue
        seen_ptrs.add(id(p))
        elem = 4 if any(name.endswith(s) for s in FP32_STRICT_SUFFIXES) else 2
        total += p.numel() * elem
    for name, b in model.named_buffers():
        if ".mixer.experts." in name:
            continue
        elem = 4 if any(name.endswith(s) for s in FP32_STRICT_SUFFIXES) else 2
        total += b.numel() * elem
    return total


_INT4_CACHE_DIRNAME = ".edama_int4_g64_cache"
_INT4_CACHE_FORMAT = "edama_compact_int4_cache_v1"
_DTYPE_TO_CODE = {torch.uint8: "U8", torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16"}
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_TO_CODE.items()}


def _shard_fingerprint(shards: list[Path], group_size: int) -> dict[str, Any]:
    return {
        "format": _INT4_CACHE_FORMAT,
        "group_size": int(group_size),
        "shards": [
            {"name": s.name, "size": int(s.stat().st_size), "mtime_ns": int(s.stat().st_mtime_ns)}
            for s in shards
        ],
    }


def _try_load_int4_cache(
    model: nn.Module,
    experts_by_layer: dict[int, Int4NemotronHExperts],
    loaded_slots: dict[int, set[tuple[int, str]]],
    model_dir: Path,
    shards: list[Path],
    group_size: int,
    target_dev: torch.device,
) -> bool:
    if os.environ.get("EDAMA_INT4_CACHE", "1").strip() == "0":
        return False
    cdir = model_dir / _INT4_CACHE_DIRNAME
    mpath = cdir / "manifest.json"
    bpath = cdir / "weights.bin"
    if not mpath.is_file() or not bpath.is_file():
        return False
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") != _shard_fingerprint(shards, group_size):
            return False
        entries = manifest.get("entries", [])
        if not entries or int(manifest.get("total_bytes", -1)) != int(bpath.stat().st_size):
            return False
        num_e = int(model.config.n_routed_experts)
        with bpath.open("rb", buffering=32 * 1024 * 1024) as fh:
            for ent in entries:
                nbytes = int(ent["nbytes"])
                dt = _CODE_TO_DTYPE[ent["dtype"]]
                shape = tuple(int(d) for d in ent["shape"])
                buf = bytearray(nbytes) if nbytes > 0 else b""
                if nbytes > 0:
                    view = memoryview(buf)
                    got = 0
                    while got < nbytes:
                        r = fh.readinto(view[got:])
                        if not r:
                            return False
                        got += r
                    cpu_t = torch.frombuffer(buf, dtype=dt).reshape(shape)
                else:
                    cpu_t = torch.empty(shape, dtype=dt)

                if ent["kind"] == "expert":
                    l_idx = int(ent["layer"])
                    attr = str(ent["attr"])
                    getattr(experts_by_layer[l_idx], attr).copy_(cpu_t, non_blocking=True)
                    if attr == "up_packed":
                        for e_i in range(num_e):
                            loaded_slots[l_idx].add((e_i, "up_proj"))
                    elif attr == "down_packed":
                        for e_i in range(num_e):
                            loaded_slots[l_idx].add((e_i, "down_proj"))
                else:
                    _set_nested_tensor(model, str(ent["key"]), cpu_t, target_dev)
        if target_dev.type == "cuda":
            torch.cuda.synchronize(target_dev)
        print(f"[compact-moe] fast-loaded prequantized INT4 cache from {cdir}", flush=True)
        return True
    except Exception as exc:
        print(f"[compact-moe] INT4 cache load skipped ({exc}); falling back to shard streaming", flush=True)
        return False


def _try_save_int4_cache(
    model: nn.Module,
    experts_by_layer: dict[int, Int4NemotronHExperts],
    non_expert_keys: list[str],
    model_dir: Path,
    shards: list[Path],
    group_size: int,
) -> None:
    if os.environ.get("EDAMA_INT4_CACHE", "1").strip() == "0":
        return
    try:
        if shutil.disk_usage(model_dir).free < 24 * (1024**3):
            return
        cdir = model_dir / _INT4_CACHE_DIRNAME
        cdir.mkdir(parents=True, exist_ok=True)
        tmp_bin = cdir / f".tmp_weights_{os.getpid()}.bin"
        entries: list[dict[str, Any]] = []
        offset = 0
        with tmp_bin.open("wb", buffering=32 * 1024 * 1024) as fh:
            for key in non_expert_keys:
                parent: Any = model
                parts = key.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                t = getattr(parent, parts[-1]).detach().cpu().contiguous()
                raw = memoryview(t.view(torch.uint8).reshape(-1).numpy())
                nbytes = int(raw.nbytes)
                fh.write(raw)
                entries.append({
                    "kind": "dense",
                    "key": key,
                    "dtype": _DTYPE_TO_CODE[t.dtype],
                    "shape": list(t.shape),
                    "offset": offset,
                    "nbytes": nbytes,
                })
                offset += nbytes
            for l_idx in sorted(experts_by_layer.keys()):
                ex = experts_by_layer[l_idx]
                for attr in ("up_packed", "up_scales", "down_packed", "down_scales"):
                    t = getattr(ex, attr).detach().cpu().contiguous()
                    raw = memoryview(t.view(torch.uint8).reshape(-1).numpy())
                    nbytes = int(raw.nbytes)
                    fh.write(raw)
                    entries.append({
                        "kind": "expert",
                        "layer": l_idx,
                        "attr": attr,
                        "dtype": _DTYPE_TO_CODE[t.dtype],
                        "shape": list(t.shape),
                        "offset": offset,
                        "nbytes": nbytes,
                    })
                    offset += nbytes
        manifest = {
            "fingerprint": _shard_fingerprint(shards, group_size),
            "total_bytes": offset,
            "entries": entries,
        }
        bpath = cdir / "weights.bin"
        mpath = cdir / "manifest.json"
        tmp_m = cdir / f".tmp_manifest_{os.getpid()}.json"
        tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_bin, bpath)
        os.replace(tmp_m, mpath)
        print(f"[compact-moe] saved fast INT4 binary cache ({offset / (1024**3):.2f} GiB) -> {cdir}", flush=True)
    except Exception as exc:
        print(f"[compact-moe] INT4 cache save skipped: {exc}", flush=True)


def _apply_hub_kernels_if_cuda(target_dev: torch.device) -> dict[str, str]:
    import sys

    if target_dev.type != "cuda":
        return {}
    from edama_ft.train_lora import activate_hub_mamba_kernels, enforce_single_gpu0

    enforce_single_gpu0()
    mh_name = "transformers.models.nemotron_h.modeling_nemotron_h"
    if mh_name in sys.modules and "mamba_ssm" not in sys.modules:
        return {}
    return activate_hub_mamba_kernels()


def load_compact_edama_model(
    model_name_or_path: str,
    vram_budget_gib: float | None = None,
    low_vram: bool = True,
    group_size: int = 64,
    headroom_gib: float = 6.5,
    device_index: int = 0,
    compute_device: str | torch.device | None = None,
) -> NemotronHForCausalLM:
    if compute_device is not None:
        target_dev = torch.device(compute_device)
    else:
        target_dev = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")

    if target_dev.type == "cuda":
        if device_index != 0:
            raise RuntimeError(f"Only device_index=0 is permitted, got {device_index}.")
        from edama_ft.train_lora import enforce_single_gpu0

        enforce_single_gpu0()
        free_gib = torch.cuda.mem_get_info(device_index)[0] / (1024**3)
        effective_budget_gib = free_gib if vram_budget_gib is None else float(vram_budget_gib)
    else:
        effective_budget_gib = 16.0 if vram_budget_gib is None else float(vram_budget_gib)

    model_dir = _resolve_model_dir(model_name_or_path)
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    config._attn_implementation = "sdpa"
    config.use_cache = False

    # causal_conv1d hub kernel requires channel-last stride multiples of 8 (satisfied by edama's mamba_num_heads=64).
    use_hub_kernels = target_dev.type == "cuda" and (int(getattr(config, "mamba_num_heads", 0)) % 8 == 0)
    active_kernels = _apply_hub_kernels_if_cuda(target_dev) if use_hub_kernels else {}

    if target_dev.type == "cuda" and (not low_vram or effective_budget_gib >= 68.0):
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            device_map={"": device_index},
            low_cpu_mem_usage=True,
            experts_implementation="grouped_mm",
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        torch.cuda.empty_cache()
        model._compact_moe_info = {
            "mode": "bf16_full",
            "model_dir": str(model_dir),
            "effective_budget_gib": effective_budget_gib,
            "gpu_moe_layers": 0,
            "cpu_moe_layers": 0,
        }
        print(
            f"[compact-moe] loaded full BF16 ({effective_budget_gib:.2f} GiB budget) "
            f"| kernels={active_kernels or 'reference'} "
            f"| free_vram={torch.cuda.mem_get_info(device_index)[0] / (1024**3):.2f} GiB",
            flush=True,
        )
        return model

    # Import NemotronHForCausalLM after hub Mamba kernels are registered so fast paths bind cleanly.
    from transformers import NemotronHForCausalLM

    with torch.device("meta"):
        model = NemotronHForCausalLM(config)

    non_expert_bytes = _estimate_non_expert_bytes(model)
    per_moe_bytes = _estimate_per_moe_layer_bytes(config, group_size=group_size)
    moe_layer_ids = [idx for idx, btype in enumerate(config.layers_block_type) if btype == "moe"]

    if non_expert_bytes > (1024**3) and target_dev.type == "cuda" and effective_budget_gib < 14.0:
        raise RuntimeError(
            f"VRAM budget {effective_budget_gib:.2f} GiB is below the 14.0 GiB minimum for edama-31b low-VRAM loading."
        )

    eff_headroom_gib = 0.0 if (non_expert_bytes < 100 * (1024**2) and effective_budget_gib < 1.0) else headroom_gib
    avail_for_moe_bytes = max(0.0, (effective_budget_gib - eff_headroom_gib) * (1024**3) - non_expert_bytes)
    num_gpu_moe = min(len(moe_layer_ids), int(avail_for_moe_bytes // max(1, per_moe_bytes)))
    gpu_moe_set = set(moe_layer_ids[:num_gpu_moe])

    quant_dev = target_dev
    experts_by_layer: dict[int, Int4NemotronHExperts] = {}
    loaded_slots: dict[int, set[tuple[int, str]]] = {}
    for layer_idx in moe_layer_ids:
        on_gpu = (layer_idx in gpu_moe_set) and (target_dev.type == "cuda")
        storage_dev = target_dev if on_gpu else torch.device("cpu")
        mod = Int4NemotronHExperts(
            config,
            group_size=group_size,
            storage_device=storage_dev,
            pin_memory=(not on_gpu and target_dev.type == "cuda"),
        )
        model.model.layers[layer_idx].mixer.experts = mod
        experts_by_layer[layer_idx] = mod
        loaded_slots[layer_idx] = set()

    shards = _list_checkpoint_shards(model_dir)
    cache_hit = _try_load_int4_cache(
        model, experts_by_layer, loaded_slots, model_dir, shards, group_size, target_dev
    )
    if not cache_hit:
        non_expert_keys: list[str] = []
        pending_single: dict[tuple[int, str], list[tuple[int, torch.Tensor]]] = {}

        def _flush_pending(lp_key: tuple[int, str]) -> None:
            items = pending_single.get(lp_key)
            if not items:
                return
            l_i, pr_name = lp_key
            e_ids = [x[0] for x in items]
            stacked = torch.stack([x[1] for x in items], dim=0)
            experts_by_layer[l_i].load_expert_batch(e_ids, pr_name, stacked, quant_dev)
            for e_i in e_ids:
                loaded_slots[l_i].add((e_i, pr_name))
            items.clear()

        for shard_idx, shard_path in enumerate(shards, start=1):
            for raw_key, raw_tensor in _iter_safetensors_sequential(shard_path):
                norm_key = "model." + raw_key[len("backbone.") :] if raw_key.startswith("backbone.") else raw_key
                m_single = EXPERT_SINGLE_RE.match(norm_key)
                if m_single:
                    l_idx = int(m_single.group("layer"))
                    e_idx = int(m_single.group("expert"))
                    proj = m_single.group("proj")
                    if l_idx in experts_by_layer:
                        lp = (l_idx, proj)
                        lst = pending_single.setdefault(lp, [])
                        lst.append((e_idx, raw_tensor))
                        if len(lst) >= 32:
                            _flush_pending(lp)
                    del raw_tensor
                    continue
                m_packed = EXPERT_PACKED_RE.match(norm_key)
                if m_packed:
                    l_idx = int(m_packed.group("layer"))
                    proj = m_packed.group("proj")
                    if l_idx in experts_by_layer:
                        total_e = int(raw_tensor.shape[0])
                        for s0 in range(0, total_e, 32):
                            s1 = min(s0 + 32, total_e)
                            e_ids = list(range(s0, s1))
                            experts_by_layer[l_idx].load_expert_batch(e_ids, proj, raw_tensor[s0:s1], quant_dev)
                            for e_i in e_ids:
                                loaded_slots[l_idx].add((e_i, proj))
                    del raw_tensor
                    continue
                _set_nested_tensor(model, norm_key, raw_tensor, target_dev)
                non_expert_keys.append(norm_key)
                del raw_tensor
            for lp in list(pending_single.keys()):
                _flush_pending(lp)
            if target_dev.type == "cuda":
                torch.cuda.empty_cache()
            if len(shards) > 1:
                print(f"[compact-moe] streamed shard {shard_idx}/{len(shards)}: {shard_path.name}", flush=True)

        _try_save_int4_cache(model, experts_by_layer, non_expert_keys, model_dir, shards, group_size)

    if config.tie_word_embeddings and model.lm_head.weight.is_meta:
        model.tie_weights()

    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain after streaming load: {meta_left[:10]}")
    for l_idx, slots in loaded_slots.items():
        expected = int(config.n_routed_experts) * 2
        if len(slots) != expected:
            raise RuntimeError(f"MoE layer {l_idx} populated {len(slots)}/{expected} expert tensors.")

    for p in model.parameters():
        p.requires_grad_(False)

    info: dict[str, Any] = {
        "mode": "int4_moe_compact",
        "model_dir": str(model_dir),
        "group_size": group_size,
        "effective_budget_gib": effective_budget_gib,
        "headroom_gib": eff_headroom_gib,
        "non_expert_gib": non_expert_bytes / (1024**3),
        "per_moe_layer_gib": per_moe_bytes / (1024**3),
        "gpu_moe_layers": len(gpu_moe_set) if target_dev.type == "cuda" else 0,
        "cpu_moe_layers": len(moe_layer_ids) - (len(gpu_moe_set) if target_dev.type == "cuda" else 0),
        "total_moe_layers": len(moe_layer_ids),
        "loaded_from_int4_cache": bool(cache_hit),
    }
    model._compact_moe_info = info
    extra = (
        f" | alloc={torch.cuda.memory_allocated(device_index) / (1024**3):.2f}GiB"
        f" free={torch.cuda.mem_get_info(device_index)[0] / (1024**3):.2f}GiB"
        if target_dev.type == "cuda"
        else ""
    )
    print(
        f"[compact-moe] ready: budget={effective_budget_gib:.2f}GiB non_expert={info['non_expert_gib']:.2f}GiB "
        f"moe_gpu={info['gpu_moe_layers']}/{info['total_moe_layers']} moe_cpu_pinned={info['cpu_moe_layers']} "
        f"({info['per_moe_layer_gib']:.3f}GiB/layer) kernels={active_kernels or 'reference'}{extra}",
        flush=True,
    )
    return model
