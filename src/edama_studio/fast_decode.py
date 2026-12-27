from __future__ import annotations

import math
import os
import weakref
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.generation.logits_process import (
    LogitsProcessorList,
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from edama_ft.engram import (
    _SESSION_ATTN_WINDOW,
    EdamaEngramLayer,
    EdamaEngramSidecar,
    _unwrap_backbone,
    get_attached_engram_sidecar,
)
from edama_ft.looped_lora import get_looped_lora_controller

_RUNNER_ATTR = "_edama_static_runner"
_SIDECAR_RUNNER_ATTR = "_edama_sidecar_runner"
_KNOWN_SIDECARS_ATTR = "_edama_known_sidecars"
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})
_SUPPORTED_GENERATE_KWARGS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "do_sample",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "eos_token_id",
        "pad_token_id",
        "use_cache",
        "num_beams",
        "num_return_sequences",
        "output_scores",
        "output_logits",
        "output_attentions",
        "output_hidden_states",
        "return_dict_in_generate",
        "generation_config",
        "stopping_criteria",
        "logits_processor",
        "streamer",
        "cache",
        "past_key_values",
    }
)


def is_cuda_graph_enabled() -> bool:
    """Setting EDAMA_CUDA_GRAPH=0 disables StaticCudaGraphRunner and falls back to standard generation."""
    return os.environ.get("EDAMA_CUDA_GRAPH", "1").strip().lower() not in _FALSY_ENV


def is_fast_decode_enabled() -> bool:
    return (
        os.environ.get("EDAMA_FAST_DECODE", "0").strip().lower() in _TRUTHY_ENV
        and os.environ.get("EDAMA_GPU_MOE_BACKEND", "").strip().lower() == "cuda"
        and is_cuda_graph_enabled()
    )


def _is_fast_decode_device(device: torch.device) -> bool:
    return device.type == "cuda"


def _get_cuda_moe_module() -> Any | None:
    try:
        from edama_studio import cuda_moe

        return cuda_moe
    except ImportError:
        return None


def _rms_eps(norm_mod: nn.Module) -> float:
    return float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-5)))


def _unwrap_lm_head(model: nn.Module) -> nn.Linear | None:
    cur: Any = model
    for _ in range(5):
        if hasattr(cur, "lm_head") and isinstance(cur.lm_head, nn.Linear):
            return cur.lm_head
        if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            nxt = cur.get_base_model()
            if nxt is not cur:
                cur = nxt
                continue
        if hasattr(cur, "model") and isinstance(cur.model, nn.Module):
            cur = cur.model
            continue
        break
    return None


def invalidate_static_runner(model: nn.Module | None) -> bool:
    if model is None:
        return False
    cleared = False
    try:
        backbone = _unwrap_backbone(model)
        if _RUNNER_ATTR in backbone.__dict__:
            backbone.__dict__.pop(_RUNNER_ATTR, None)
            cleared = True
        known = backbone.__dict__.pop(_KNOWN_SIDECARS_ATTR, None)
        if known is not None:
            for sc in list(known):
                if _SIDECAR_RUNNER_ATTR in sc.__dict__:
                    sc.__dict__.pop(_SIDECAR_RUNNER_ATTR, None)
                    cleared = True
    except ValueError:
        pass
    for mod in model.modules():
        if _RUNNER_ATTR in mod.__dict__:
            mod.__dict__.pop(_RUNNER_ATTR, None)
            cleared = True
        known_mod = mod.__dict__.pop(_KNOWN_SIDECARS_ATTR, None)
        if known_mod is not None:
            for sc in list(known_mod):
                if _SIDECAR_RUNNER_ATTR in sc.__dict__:
                    sc.__dict__.pop(_SIDECAR_RUNNER_ATTR, None)
                    cleared = True
    return cleared


def _adapter_signature(model: nn.Module, backbone: nn.Module, sidecar: EdamaEngramSidecar | None) -> tuple[Any, ...]:
    ctrl = get_looped_lora_controller(model)
    ctrl_sig: Any = None
    if ctrl is not None:
        sample_params = tuple((p.data_ptr(), int(p._version)) for p in list(ctrl.parameters())[:4])
        ctrl_sig = (id(ctrl), ctrl.cfg, sample_params)

    peft_list: list[Any] = []
    for m in backbone.modules():
        la = getattr(m, "lora_A", None)
        lb = getattr(m, "lora_B", None)
        if isinstance(la, (dict, nn.ModuleDict)) and len(la) > 0:
            adapter_ptrs = tuple(
                (
                    str(name),
                    la[name].weight.data_ptr(),
                    int(la[name].weight._version),
                    lb[name].weight.data_ptr() if isinstance(lb, (dict, nn.ModuleDict)) and name in lb else 0,
                )
                for name in sorted(la.keys())
            )
            peft_list.append(
                (
                    tuple(getattr(m, "active_adapters", ())),
                    bool(getattr(m, "merged", False)),
                    bool(getattr(m, "disable_adapters", False)),
                    adapter_ptrs,
                )
            )
            break
    peft_sig: Any = tuple(peft_list) if peft_list else None

    eng_sig: Any = None
    if sidecar is not None:
        layer_ptrs = tuple(
            (
                int(lid),
                el.key_proj.weight.data_ptr(),
                int(el.key_proj.weight._version),
                el.value_proj.weight.data_ptr(),
                int(el.value_proj.weight._version),
                el.uni_proj.weight.data_ptr(),
                int(el.uni_proj.weight._version),
                el.short_conv.conv.weight.data_ptr(),
                int(el.short_conv.conv.weight._version),
                el.multi_head_embedding.embedding.weight.data_ptr(),
                int(el.multi_head_embedding.embedding.weight._version),
                el.uni_embed.weight.data_ptr(),
                int(el.uni_embed.weight._version),
                el.output_scale.data_ptr(),
                int(el.output_scale._version),
                float(el.output_scale.detach().item()),
                el.attn_scale.data_ptr(),
                int(el.attn_scale._version),
                float(el.attn_scale.detach().item()),
                bool(float(el.attn_scale.detach().abs().item()) > 0.0) or (int(lid) in sidecar._session.mem_keys),
            )
            for lid, el in sorted(sidecar.layers.items(), key=lambda kv: int(kv[0]))
        )
        eng_sig = (
            id(sidecar),
            bool(sidecar.cpu_offload),
            tuple(int(k) for k in sidecar.cfg.layer_ids),
            layer_ptrs,
        )
    return (id(model), id(backbone), ctrl_sig, peft_sig, eng_sig)


def _layer_is_device_resident(blk: nn.Module, dev: torch.device) -> bool:
    ex = getattr(getattr(blk, "mixer", None), "experts", None)
    if ex is not None:
        if callable(getattr(ex, "matrices", None)):
            if any(t.device != dev for t in ex.matrices()):
                return False
        for attr in ("up_q2", "up_packed", "down_q2", "down_packed"):
            buf = getattr(ex, attr, None)
            if isinstance(buf, torch.Tensor) and buf.device != dev:
                return False
    for p in blk.parameters():
        if p.device != dev:
            return False
    for b in blk.buffers():
        if b.device != dev:
            return False
    return True


def _has_unsupported_generation_config(gcfg: Any) -> bool:
    if gcfg is None:
        return False
    if int(getattr(gcfg, "num_beams", 1) or 1) != 1:
        return True
    if int(getattr(gcfg, "num_return_sequences", 1) or 1) != 1:
        return True
    if getattr(gcfg, "guidance_scale", None) not in (None, 1, 1.0):
        return True
    if int(getattr(gcfg, "no_repeat_ngram_size", 0) or 0) > 0:
        return True
    if int(getattr(gcfg, "encoder_no_repeat_ngram_size", 0) or 0) > 0:
        return True
    if int(getattr(gcfg, "min_new_tokens", 0) or 0) > 0:
        return True
    if int(getattr(gcfg, "min_length", 0) or 0) > 0:
        return True
    for flag in (
        "bad_words_ids",
        "suppress_tokens",
        "begin_suppress_tokens",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "sequence_bias",
        "penalty_alpha",
        "exponential_decay_length_penalty",
        "watermarking_config",
    ):
        if getattr(gcfg, flag, None) is not None:
            return True
    for cutoff_attr in ("typical_p",):
        val = getattr(gcfg, cutoff_attr, None)
        if val is not None and float(val) < 1.0:
            return True
    for eps_attr in ("epsilon_cutoff", "eta_cutoff"):
        val = getattr(gcfg, eps_attr, None)
        if val is not None and float(val) > 0.0:
            return True
    if bool(getattr(gcfg, "renormalize_logits", False)) or bool(getattr(gcfg, "remove_invalid_values", False)):
        return True
    if any(
        bool(getattr(gcfg, out_flag, False))
        for out_flag in ("output_scores", "output_logits", "output_attentions", "output_hidden_states", "return_dict_in_generate")
    ):
        return True
    return False


def _resolve_max_new_tokens(model: nn.Module, kwargs: Mapping[str, Any]) -> int | None:
    raw = kwargs.get("max_new_tokens")
    if raw is None:
        gcfg = getattr(model, "generation_config", None)
        raw = getattr(gcfg, "max_new_tokens", None) if gcfg is not None else None
    return None if raw is None else int(raw)


def _resolve_sampling_settings(model: nn.Module, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    gcfg = getattr(model, "generation_config", None)

    if "temperature" in kwargs and kwargs["temperature"] is not None:
        temperature = float(kwargs["temperature"])
    else:
        raw_t = getattr(gcfg, "temperature", 1.0) if gcfg is not None else 1.0
        temperature = 1.0 if raw_t is None else float(raw_t)

    if "do_sample" in kwargs and kwargs["do_sample"] is not None:
        do_sample = bool(kwargs["do_sample"])
    elif "temperature" in kwargs and kwargs["temperature"] is not None and temperature <= 0.0:
        do_sample = False
    else:
        do_sample = bool(getattr(gcfg, "do_sample", False)) if gcfg is not None else False

    if "top_k" in kwargs and kwargs["top_k"] is not None:
        top_k = int(kwargs["top_k"])
    else:
        raw_tk = getattr(gcfg, "top_k", None) if gcfg is not None else None
        top_k = 0 if raw_tk is None else int(raw_tk)

    if "top_p" in kwargs and kwargs["top_p"] is not None:
        top_p = float(kwargs["top_p"])
    else:
        raw_tp = getattr(gcfg, "top_p", None) if gcfg is not None else None
        top_p = 1.0 if raw_tp is None else float(raw_tp)

    if "min_p" in kwargs and kwargs["min_p"] is not None:
        min_p = float(kwargs["min_p"])
    else:
        raw_mp = getattr(gcfg, "min_p", None) if gcfg is not None else None
        min_p = 0.0 if raw_mp is None else float(raw_mp)

    if "repetition_penalty" in kwargs and kwargs["repetition_penalty"] is not None:
        rep_pen = float(kwargs["repetition_penalty"])
    else:
        raw_rp = getattr(gcfg, "repetition_penalty", 1.0) if gcfg is not None else 1.0
        rep_pen = 1.0 if raw_rp is None else float(raw_rp)

    if "eos_token_id" in kwargs:
        raw_eos = kwargs["eos_token_id"]
    else:
        raw_eos = getattr(gcfg, "eos_token_id", None) if gcfg is not None else None
    eos_set: set[int] = set()
    if isinstance(raw_eos, int):
        eos_set.add(int(raw_eos))
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_set.update(int(x) for x in raw_eos if x is not None)

    return {
        "do_sample": do_sample,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "min_p": min_p,
        "repetition_penalty": rep_pen,
        "eos_set": eos_set,
    }


def explain_fast_generate_eligibility(model: nn.Module, kwargs: Mapping[str, Any]) -> str | None:
    if (
        os.environ.get("EDAMA_FAST_DECODE", "0").strip().lower() not in _TRUTHY_ENV
        or os.environ.get("EDAMA_GPU_MOE_BACKEND", "").strip().lower() != "cuda"
    ):
        return "opt_in_disabled"
    if not is_cuda_graph_enabled():
        return "cuda_graph_disabled"
    if model.training:
        return "model_training"
    if not (set(kwargs.keys()) <= _SUPPORTED_GENERATE_KWARGS) or kwargs.get("generation_config") is not None:
        return "unsupported_kwargs"
    if kwargs.get("streamer") is not None:
        return "external_streamer_present"

    input_ids = kwargs.get("input_ids")
    if (
        not isinstance(input_ids, torch.Tensor)
        or not _is_fast_decode_device(input_ids.device)
        or input_ids.ndim != 2
        or int(input_ids.shape[0]) != 1
        or int(input_ids.shape[1]) < 1
    ):
        return "invalid_input_ids"

    max_new_tokens = _resolve_max_new_tokens(model, kwargs)
    if max_new_tokens is None:
        return "missing_max_new_tokens"
    if max_new_tokens <= 1:
        return "single_token_request"

    if not bool(kwargs.get("use_cache", True)):
        return "cache_disabled"
    if int(kwargs.get("num_beams", 1) or 1) != 1 or int(kwargs.get("num_return_sequences", 1) or 1) != 1:
        return "unsupported_beam_or_batch"
    if any(
        bool(kwargs.get(flag, False))
        for flag in ("output_scores", "output_logits", "output_attentions", "output_hidden_states", "return_dict_in_generate")
    ):
        return "unsupported_output_flags"
    if _has_unsupported_generation_config(getattr(model, "generation_config", None)):
        return "unsupported_generation_config"

    samp = _resolve_sampling_settings(model, kwargs)
    if samp["do_sample"] and samp["temperature"] <= 0.0:
        return "invalid_temperature"
    if samp["top_k"] < 0 or not (0.0 < samp["top_p"] <= 1.0) or not (0.0 <= samp["min_p"] <= 1.0) or samp["repetition_penalty"] <= 0.0:
        return "invalid_sampling_params"

    attn_mask = kwargs.get("attention_mask")
    if attn_mask is not None:
        if not isinstance(attn_mask, torch.Tensor) or tuple(attn_mask.shape) != tuple(input_ids.shape):
            return "invalid_attention_mask"
        if not bool(torch.all(attn_mask != 0).item()):
            return "masked_padding_present"

    incoming_cache = kwargs.get("cache")
    if incoming_cache is None and "past_key_values" in kwargs:
        incoming_cache = kwargs.get("past_key_values")
    if incoming_cache is not None:
        if not isinstance(incoming_cache, DynamicCache) or not hasattr(incoming_cache, "get_seq_length"):
            return "unsupported_cache_type"
        past_seen = int(incoming_cache.get_seq_length())
        if past_seen < 0 or past_seen >= int(input_ids.shape[1]):
            return "incompatible_cache_length"

    try:
        backbone = _unwrap_backbone(model)
    except ValueError:
        return "unrecognized_backbone"

    dev = input_ids.device
    emb_mod = getattr(backbone, "embeddings", None)
    norm_f = getattr(backbone, "norm_f", None)
    lm_head = _unwrap_lm_head(model)
    if (
        not isinstance(emb_mod, nn.Embedding)
        or emb_mod.weight.dtype != torch.bfloat16
        or emb_mod.weight.device != dev
        or emb_mod._forward_pre_hooks
        or norm_f is None
        or getattr(norm_f, "weight", None) is None
        or norm_f.weight.dtype != torch.bfloat16
        or norm_f.weight.device != dev
        or lm_head is None
        or lm_head.weight.dtype != torch.bfloat16
        or lm_head.weight.device != dev
    ):
        return "incompatible_backbone_or_head"

    cfg = backbone.config
    q_heads = int(getattr(cfg, "num_attention_heads", 0) or 0)
    kv_heads = int(getattr(cfg, "num_key_value_heads", 0) or 0)
    mamba_sig: tuple[int, ...] | None = None
    attn_sig: tuple[int, float] | None = None

    for blk in backbone.layers:
        bt = getattr(blk, "block_type", None)
        if bt not in ("linear_attention", "full_attention", "moe", "mlp"):
            return "unsupported_block_type"
        b_norm = getattr(blk, "norm", None)
        if b_norm is None or getattr(b_norm, "weight", None) is None or b_norm.weight.dtype != torch.bfloat16:
            return "incompatible_norm_dtype"
        mx = getattr(blk, "mixer", None)
        if mx is None:
            return "missing_mixer"
        if bt == "linear_attention":
            conv_w = getattr(getattr(mx, "conv1d", None), "weight", None)
            m_norm = getattr(mx, "norm", None)
            in_proj_w = getattr(getattr(mx, "in_proj", None), "weight", None)
            if (
                conv_w is None
                or int(conv_w.shape[-1]) != 4
                or int(getattr(mx, "ssm_state_size", 0)) != 128
                or getattr(mx, "activation", "silu") not in ("silu", "swish")
                or tuple(getattr(mx, "time_step_limit", (0.0, float("inf")))) != (0.0, float("inf"))
                or m_norm is None
                or getattr(m_norm, "weight", None) is None
                or bool(getattr(m_norm, "norm_before_gate", False))
                or int(getattr(m_norm, "group_size", 0)) != int(mx.intermediate_size) // max(1, int(mx.n_groups))
                or (in_proj_w is not None and in_proj_w.device != dev)
            ):
                return "incompatible_mamba_layer"
            cur_msig = (
                int(mx.intermediate_size),
                int(mx.conv_dim),
                int(mx.num_heads),
                int(mx.head_dim),
                int(mx.n_groups),
                int(mx.ssm_state_size),
            )
            if mamba_sig is None:
                mamba_sig = cur_msig
            elif mamba_sig != cur_msig:
                return "heterogeneous_mamba_layers"
        elif bt == "full_attention":
            q_proj_w = getattr(getattr(mx, "q_proj", None), "weight", None)
            if (
                int(getattr(mx, "head_dim", 0)) != 128
                or q_heads <= 0
                or kv_heads <= 0
                or (q_heads % kv_heads) != 0
                or (q_proj_w is not None and q_proj_w.device != dev)
            ):
                return "incompatible_attention_layer"
            cur_asig = (int(mx.head_dim), float(mx.scaling))
            if attn_sig is None:
                attn_sig = cur_asig
            elif attn_sig != cur_asig:
                return "heterogeneous_attention_layers"

    sidecar = get_attached_engram_sidecar(model)
    if sidecar is not None:
        if sidecar.training:
            return "sidecar_training"
        for el in sidecar.layers.values():
            if el.key_proj.weight.dtype != torch.bfloat16 or el.value_proj.weight.dtype != torch.bfloat16:
                return "incompatible_sidecar_dtype"

    cuda_moe = _get_cuda_moe_module()
    if cuda_moe is None or not callable(getattr(cuda_moe, "load_native_cuda_moe", None)):
        return "cuda_bindings_missing"
    kern = cuda_moe.load_native_cuda_moe()
    if kern is None or int(getattr(kern, "version", 0)) < 300:
        return "cuda_kernel_unavailable"
    return None


def can_use_fast_generate(model: nn.Module, kwargs: Mapping[str, Any]) -> bool:
    return explain_fast_generate_eligibility(model, kwargs) is None


class StaticCudaGraphRunner:
    """Captures T=1 CUDA Graph decode over the contiguous GPU-resident prefix of NemotronH."""

    def __init__(
        self,
        model: nn.Module,
        backbone: nn.Module,
        lm_head: nn.Linear,
        sidecar: EdamaEngramSidecar | None,
        cuda_moe: Any,
        kernel: Any,
        max_cache_len: int,
    ) -> None:
        self._model_ref = weakref.ref(model)
        self._backbone_ref = weakref.ref(backbone)
        self._lm_head_ref = weakref.ref(lm_head)
        self._sidecar_ref = weakref.ref(sidecar) if sidecar is not None else None
        self.cuda_moe = cuda_moe
        self.kernel = kernel
        self.dev = lm_head.weight.device
        self.max_cache_len = int(max_cache_len)
        self.cfg = backbone.config
        self.hidden_size = int(self.cfg.hidden_size)
        self.num_layers = len(backbone.layers)
        self.block_types = [blk.block_type for blk in backbone.layers]

        self.first_cpu_layer = self.num_layers
        for idx, blk in enumerate(backbone.layers):
            if not _layer_is_device_resident(blk, self.dev):
                self.first_cpu_layer = idx
                break

        self.mamba_indices = [i for i, bt in enumerate(self.block_types) if bt == "linear_attention"]
        self.attn_indices = [i for i, bt in enumerate(self.block_types) if bt == "full_attention"]
        self.mamba_slot = {l_idx: s for s, l_idx in enumerate(self.mamba_indices)}
        self.attn_slot = {l_idx: s for s, l_idx in enumerate(self.attn_indices)}

        n_mamba = len(self.mamba_indices)
        n_attn = len(self.attn_indices)
        if n_mamba > 0:
            m0 = backbone.layers[self.mamba_indices[0]].mixer
            self.m_inter = int(m0.intermediate_size)
            self.m_conv_dim = int(m0.conv_dim)
            self.m_heads = int(m0.num_heads)
            self.m_head_dim = int(m0.head_dim)
            self.m_groups = int(m0.n_groups)
            self.m_ssm_dim = int(m0.ssm_state_size)
            self.all_mamba_conv = torch.zeros((n_mamba, 1, self.m_conv_dim, 4), dtype=torch.bfloat16, device=self.dev)
            self.all_mamba_rec = torch.zeros(
                (n_mamba, 1, self.m_heads, self.m_head_dim, self.m_ssm_dim),
                dtype=torch.float32,
                device=self.dev,
            )
        else:
            self.m_inter = self.m_conv_dim = self.m_heads = self.m_head_dim = self.m_groups = self.m_ssm_dim = 0
            self.all_mamba_conv = torch.zeros((0,), dtype=torch.bfloat16, device=self.dev)
            self.all_mamba_rec = torch.zeros((0,), dtype=torch.float32, device=self.dev)

        self.mamba_conv_w: list[torch.Tensor] = []
        self.mamba_conv_b: list[torch.Tensor | None] = []
        self.mamba_A_log: list[torch.Tensor] = []
        self.mamba_D: list[torch.Tensor | None] = []
        self.mamba_dt_bias: list[torch.Tensor | None] = []
        self.mamba_norm_w: list[torch.Tensor] = []
        for l_idx in self.mamba_indices:
            mx = backbone.layers[l_idx].mixer
            cw = mx.conv1d.weight.squeeze(1)
            self.mamba_conv_w.append(
                cw if (cw.dtype == torch.bfloat16 and cw.device == self.dev and cw.is_contiguous()) else cw.to(device=self.dev, dtype=torch.bfloat16).contiguous()
            )
            cb = mx.conv1d.bias
            self.mamba_conv_b.append(
                None if cb is None else (cb if (cb.dtype == torch.bfloat16 and cb.device == self.dev and cb.is_contiguous()) else cb.to(device=self.dev, dtype=torch.bfloat16).contiguous())
            )
            al = mx.A_log
            self.mamba_A_log.append(
                al if (al.dtype == torch.float32 and al.device == self.dev and al.is_contiguous()) else al.to(device=self.dev, dtype=torch.float32).contiguous()
            )
            dp = mx.D
            self.mamba_D.append(
                None if dp is None else (dp if (dp.dtype == torch.float32 and dp.device == self.dev and dp.is_contiguous()) else dp.to(device=self.dev, dtype=torch.float32).contiguous())
            )
            dtb = mx.dt_bias
            self.mamba_dt_bias.append(
                None if dtb is None else (dtb if (dtb.dtype == torch.float32 and dtb.device == self.dev and dtb.is_contiguous()) else dtb.to(device=self.dev, dtype=torch.float32).contiguous())
            )
            nw = mx.norm.weight
            self.mamba_norm_w.append(
                nw if (nw.dtype == torch.bfloat16 and nw.device == self.dev and nw.is_contiguous()) else nw.to(device=self.dev, dtype=torch.bfloat16).contiguous()
            )

        if n_attn > 0:
            a0 = backbone.layers[self.attn_indices[0]].mixer
            self.a_q_heads = int(self.cfg.num_attention_heads)
            self.a_kv_heads = int(self.cfg.num_key_value_heads)
            self.a_head_dim = int(a0.head_dim)
            self.a_scale = float(a0.scaling)
            self.all_attn_k = torch.zeros(
                (n_attn, self.max_cache_len, self.a_kv_heads, self.a_head_dim),
                dtype=torch.bfloat16,
                device=self.dev,
            )
            self.all_attn_v = torch.zeros(
                (n_attn, self.max_cache_len, self.a_kv_heads, self.a_head_dim),
                dtype=torch.bfloat16,
                device=self.dev,
            )
        else:
            self.a_q_heads = self.a_kv_heads = self.a_head_dim = 0
            self.a_scale = 1.0
            self.all_attn_k = torch.zeros((0,), dtype=torch.bfloat16, device=self.dev)
            self.all_attn_v = torch.zeros((0,), dtype=torch.bfloat16, device=self.dev)

        self.cur_pos_i32 = torch.zeros((1,), dtype=torch.int32, device=self.dev)

        self.engram_layer_ids: tuple[int, ...] = ()
        self._engram_layer_set: frozenset[int] = frozenset()
        self.eng_prev_comp: dict[int, torch.Tensor] = {}
        self.eng_conv: dict[int, torch.Tensor] = {}
        self.eng_attn_active: dict[int, bool] = {}
        self.eng_k: dict[int, torch.Tensor] = {}
        self.eng_v: dict[int, torch.Tensor] = {}
        self.eng_base_pos_i32: dict[int, torch.Tensor] = {}
        self._eng_base_pos_host: dict[int, int] = {}
        self.eng_cpu_embeds_1: dict[int, torch.Tensor] = {}
        self.eng_cpu_prev_comp: dict[int, torch.Tensor] = {}

        if sidecar is not None:
            lids: list[int] = []
            for lid_str, el in sidecar.layers.items():
                lid = int(lid_str)
                lids.append(lid)
                el._ensure_device(self.dev)
                pad_k = el.hasher.max_ngram_size - 1
                pad_conv = el.short_conv.pad_len
                engram_dim = int(el.key_proj.in_features)
                self.eng_prev_comp[lid] = torch.full(
                    (1, pad_k),
                    el.hasher.compressed_pad_id,
                    dtype=torch.long,
                    device=self.dev,
                )
                self.eng_conv[lid] = torch.zeros((1, self.hidden_size, pad_conv), dtype=torch.bfloat16, device=self.dev)
                attn_on = bool(float(el.attn_scale.detach().abs().item()) > 0.0) or (lid in sidecar._session.mem_keys)
                self.eng_attn_active[lid] = attn_on
                if attn_on:
                    target_dt = el.key_proj.weight.dtype
                    self.eng_k[lid] = torch.zeros((self.max_cache_len, self.hidden_size), dtype=target_dt, device=self.dev)
                    self.eng_v[lid] = torch.zeros((self.max_cache_len, self.hidden_size), dtype=target_dt, device=self.dev)
                    self.eng_base_pos_i32[lid] = torch.zeros((1,), dtype=torch.int32, device=self.dev)
                    self._eng_base_pos_host[lid] = 0
                if el.multi_head_embedding.cpu_offload:
                    self.eng_cpu_embeds_1[lid] = torch.zeros((1, 1, engram_dim), dtype=torch.bfloat16, device=self.dev)
                    self.eng_cpu_prev_comp[lid] = torch.full((1, pad_k), el.hasher.compressed_pad_id, dtype=torch.long)
            self.engram_layer_ids = tuple(lids)
            self._engram_layer_set = frozenset(lids)

        self.pos_arange_i32 = (
            torch.arange(self.max_cache_len, dtype=torch.int32, device=self.dev)
            if any(self.eng_attn_active.values())
            else torch.zeros((0,), dtype=torch.int32, device=self.dev)
        )
        self.static_ids_1 = torch.zeros((1, 1), dtype=torch.long, device=self.dev)
        self.graph_1: torch.cuda.CUDAGraph | None = None
        self.graph_out_1: torch.Tensor | None = None
        self._capture_graphs()

    @property
    def backbone(self) -> nn.Module:
        bb = self._backbone_ref()
        if bb is None:
            raise RuntimeError("Backbone was released before StaticCudaGraphRunner step")
        return bb

    @property
    def lm_head(self) -> nn.Linear:
        lh = self._lm_head_ref()
        if lh is None:
            raise RuntimeError("LM head was released before StaticCudaGraphRunner step")
        return lh

    @property
    def sidecar(self) -> EdamaEngramSidecar | None:
        return self._sidecar_ref() if self._sidecar_ref is not None else None

    def _get_engram_layer(self, lid: int) -> EdamaEngramLayer:
        sc = self.sidecar
        if sc is None:
            raise RuntimeError("Engram sidecar was released before StaticCudaGraphRunner step")
        return sc.layers[str(lid)]

    def _engram_forward_static(self, lid: int, h: torch.Tensor, raw_ids: torch.Tensor) -> torch.Tensor:
        el = self._get_engram_layer(lid)
        t_dim = int(raw_ids.shape[1])
        pad_k = el.hasher.max_ngram_size - 1
        pad_conv = el.short_conv.pad_len
        target_dtype = el.key_proj.weight.dtype

        if el.multi_head_embedding.cpu_offload:
            embeds_cast = self.eng_cpu_embeds_1[lid]
        else:
            clamped = raw_ids.clamp(min=0, max=el.hasher.lookup_table.numel() - 1)
            comp = el.hasher.lookup_table[clamped]
            window = torch.cat([self.eng_prev_comp[lid], comp], dim=1)
            if pad_k > 0:
                self.eng_prev_comp[lid].copy_(window[:, -pad_k:])
            shifts = [window[:, pad_k - k : pad_k - k + t_dim] for k in range(el.hasher.max_ngram_size)]
            all_hashes: list[torch.Tensor] = []
            mod_offset = 0
            for idx, n in enumerate(range(2, el.hasher.max_ngram_size + 1)):
                mix = shifts[0] * el.hasher.multipliers[0]
                for k in range(1, n):
                    mix = torch.bitwise_xor(mix, shifts[k] * el.hasher.multipliers[k])
                mix = torch.bitwise_and(mix, 0x7FFFFFFFFFFFFFFF)
                n_heads = el.hasher.ngram_head_counts[idx]
                for j in range(n_heads):
                    all_hashes.append(torch.remainder(mix, el.hasher.head_mods[mod_offset + j]))
                mod_offset += n_heads
            hashes = torch.stack(all_hashes, dim=-1)
            emb = el.multi_head_embedding.embedding(hashes + el.multi_head_embedding.offsets).flatten(start_dim=-2)
            uni = el.uni_embed(comp).to(dtype=el.uni_proj.weight.dtype)
            embeds_cast = emb.to(dtype=target_dtype) + el.uni_proj(uni).to(dtype=target_dtype)

        key_in = el.key_proj(embeds_cast)
        normed_key = self.cuda_moe.cuda_rmsnorm_bf16(key_in, el.key_norm.weight, _rms_eps(el.key_norm), self.kernel)
        if normed_key is None:
            normed_key = el.key_norm(key_in)
        normed_query = self.cuda_moe.cuda_rmsnorm_bf16(h, el.query_norm.weight, _rms_eps(el.query_norm), self.kernel)
        if normed_query is None:
            normed_query = el.query_norm(h)

        dot = (normed_key * normed_query).sum(dim=-1, dtype=torch.float32) / math.sqrt(self.hidden_size)
        gate = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid().unsqueeze(-1).to(target_dtype)
        raw_val = el.value_proj(embeds_cast)
        gated_val = gate * raw_val

        gv_norm = self.cuda_moe.cuda_rmsnorm_bf16(
            gated_val,
            el.short_conv.norm.weight,
            _rms_eps(el.short_conv.norm),
            self.kernel,
        )
        if gv_norm is None:
            gv_norm = el.short_conv.norm(gated_val)
        x_bct = gv_norm.transpose(1, 2)
        padded = torch.cat([self.eng_conv[lid], x_bct], dim=-1)
        if pad_conv > 0:
            self.eng_conv[lid].copy_(padded[:, :, -pad_conv:])
        conv_out = el.short_conv.act(el.short_conv.conv(padded)).transpose(1, 2).contiguous()
        delta = (gated_val + conv_out) * el.output_scale.to(target_dtype)

        if self.eng_attn_active.get(lid, False):
            ek = self.eng_k[lid]
            ev = self.eng_v[lid]
            pos_idx = self.cur_pos_i32.to(torch.long)
            ek.index_copy_(0, pos_idx, normed_key.squeeze(0))
            ev.index_copy_(0, pos_idx, raw_val.squeeze(0))
            n_heads = el.num_attn_heads
            head_dim = self.hidden_size // n_heads
            win_start = torch.maximum(self.eng_base_pos_i32[lid], self.cur_pos_i32 + (1 - _SESSION_ATTN_WINDOW))
            valid = (self.pos_arange_i32 >= win_start) & (self.pos_arange_i32 <= self.cur_pos_i32)
            q_h = normed_query.view(1, n_heads, head_dim).transpose(0, 1).float() * (1.0 / math.sqrt(head_dim))
            k_h = ek.view(self.max_cache_len, n_heads, head_dim).permute(1, 2, 0).float()
            scores = torch.bmm(q_h, k_h).masked_fill(~valid.view(1, 1, -1), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            v_h = ev.view(self.max_cache_len, n_heads, head_dim).transpose(0, 1).float()
            attn_out = torch.bmm(probs, v_h).transpose(0, 1).reshape(1, 1, self.hidden_size).to(dtype=target_dtype)
            delta = delta + attn_out * el.attn_scale.to(target_dtype)

        return h + delta.to(dtype=h.dtype)

    def _run_layer_range(self, h: torch.Tensor, raw_ids: torch.Tensor, start_l: int, end_l: int) -> torch.Tensor:
        backbone = self.backbone
        for l_idx in range(start_l, end_l):
            if l_idx in self._engram_layer_set:
                h = self._engram_forward_static(l_idx, h, raw_ids)
            blk = backbone.layers[l_idx]
            bt = self.block_types[l_idx]
            if bt == "linear_attention":
                ms = self.mamba_slot[l_idx]
                u = self.cuda_moe.cuda_rmsnorm_bf16(h, blk.norm.weight, _rms_eps(blk.norm), self.kernel)
                if u is None:
                    u = blk.norm(h)
                proj = blk.mixer.in_proj(u)
                y = self.cuda_moe.cuda_mamba2_step_bf16(
                    proj,
                    self.all_mamba_conv[ms],
                    self.mamba_conv_w[ms],
                    self.mamba_conv_b[ms],
                    self.all_mamba_rec[ms],
                    self.mamba_A_log[ms],
                    self.mamba_D[ms],
                    self.mamba_dt_bias[ms],
                    self.mamba_norm_w[ms],
                    self.m_inter,
                    self.m_conv_dim,
                    self.m_heads,
                    self.m_head_dim,
                    self.m_groups,
                    self.m_ssm_dim,
                    _rms_eps(blk.mixer.norm),
                    self.kernel,
                )
                if y is None:
                    raise RuntimeError(f"cuda_mamba2_step_bf16 returned None at layer {l_idx}")
                h = h + blk.mixer.out_proj(y)
            elif bt == "full_attention":
                aslot = self.attn_slot[l_idx]
                u = self.cuda_moe.cuda_rmsnorm_bf16(h, blk.norm.weight, _rms_eps(blk.norm), self.kernel)
                if u is None:
                    u = blk.norm(h)
                q = blk.mixer.q_proj(u)
                k = blk.mixer.k_proj(u)
                v = blk.mixer.v_proj(u)
                y = self.cuda_moe.cuda_gqa_decode_bf16(
                    q,
                    k,
                    v,
                    self.all_attn_k[aslot],
                    self.all_attn_v[aslot],
                    self.cur_pos_i32,
                    self.a_q_heads,
                    self.a_kv_heads,
                    self.a_head_dim,
                    self.max_cache_len,
                    self.a_scale,
                    0,
                    self.kernel,
                )
                if y is None:
                    raise RuntimeError(f"cuda_gqa_decode_bf16 returned None at layer {l_idx}")
                h = h + blk.mixer.o_proj(y)
            else:
                h = blk(h)
        return h

    def _forward_graph_prefix(self, static_ids: torch.Tensor) -> torch.Tensor:
        emb_mod = self.backbone.embeddings
        h = F.embedding(static_ids, emb_mod.weight, emb_mod.padding_idx)
        h = self._run_layer_range(h, static_ids, 0, self.first_cpu_layer)
        if self.first_cpu_layer == self.num_layers:
            self.cur_pos_i32.add_(1)
            u = self.cuda_moe.cuda_rmsnorm_bf16(h, self.backbone.norm_f.weight, _rms_eps(self.backbone.norm_f), self.kernel)
            if u is None:
                u = self.backbone.norm_f(h)
            return self.lm_head(u)
        return h

    def _capture_graphs(self) -> None:
        if self.sidecar is not None:
            self.sidecar._current_ids = None
        if self.dev.type != "cuda" or self.first_cpu_layer <= 0 or not is_cuda_graph_enabled():
            return
        self.cur_pos_i32.fill_(8)
        capture_stream = torch.cuda.Stream(device=self.dev)
        capture_stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            for _ in range(3):
                _ = self._forward_graph_prefix(self.static_ids_1)
        torch.cuda.current_stream(self.dev).wait_stream(capture_stream)

        g1 = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g1, stream=capture_stream):
            out1 = self._forward_graph_prefix(self.static_ids_1)

        torch.cuda.synchronize(self.dev)
        self.graph_1 = g1
        self.graph_out_1 = out1

    def load_from_prefill_cache(self, cache: DynamicCache, prompt_len: int) -> None:
        self.cur_pos_i32.fill_(int(prompt_len))
        for ms, l_idx in enumerate(self.mamba_indices):
            cs = cache.get_conv_state(l_idx)
            rs = cache.get_recurrent_state(l_idx)
            self.all_mamba_conv[ms].copy_(cs.to(dtype=torch.bfloat16))
            self.all_mamba_rec[ms].copy_(rs.to(dtype=torch.float32))
        for aslot, l_idx in enumerate(self.attn_indices):
            k_src = cache.layers[l_idx].keys[0].transpose(0, 1)
            v_src = cache.layers[l_idx].values[0].transpose(0, 1)
            slen = int(k_src.shape[0])
            self.all_attn_k[aslot, :slen].copy_(k_src.to(dtype=torch.bfloat16))
            self.all_attn_v[aslot, :slen].copy_(v_src.to(dtype=torch.bfloat16))

        sc = self.sidecar
        if sc is not None:
            sess = sc._session
            for lid in self.engram_layer_ids:
                el = self._get_engram_layer(lid)
                pc = sess.prev_compressed.get(lid)
                if pc is not None:
                    self.eng_prev_comp[lid].copy_(pc.to(self.dev))
                    if lid in self.eng_cpu_prev_comp:
                        self.eng_cpu_prev_comp[lid].copy_(pc.to("cpu"))
                else:
                    self.eng_prev_comp[lid].fill_(el.hasher.compressed_pad_id)
                    if lid in self.eng_cpu_prev_comp:
                        self.eng_cpu_prev_comp[lid].fill_(el.hasher.compressed_pad_id)
                cv = sess.conv_states.get(lid)
                if cv is not None:
                    self.eng_conv[lid].copy_(cv.to(device=self.dev, dtype=torch.bfloat16))
                else:
                    self.eng_conv[lid].zero_()
                if self.eng_attn_active.get(lid, False):
                    mk = sess.mem_keys.get(lid)
                    mv = sess.mem_values.get(lid)
                    if mk is not None and mv is not None and int(mk.shape[1]) > 0:
                        slen = min(int(mk.shape[1]), int(prompt_len), _SESSION_ATTN_WINDOW)
                        base_p = int(prompt_len) - slen
                        self._eng_base_pos_host[lid] = base_p
                        self.eng_base_pos_i32[lid].fill_(base_p)
                        self.eng_k[lid][base_p : int(prompt_len)].copy_(
                            mk[0, -slen:].to(device=self.dev, dtype=self.eng_k[lid].dtype)
                        )
                        self.eng_v[lid][base_p : int(prompt_len)].copy_(
                            mv[0, -slen:].to(device=self.dev, dtype=self.eng_v[lid].dtype)
                        )
                    else:
                        self._eng_base_pos_host[lid] = int(prompt_len)
                        self.eng_base_pos_i32[lid].fill_(int(prompt_len))
            sc._current_ids = None

    def sync_to_sidecar_session(self) -> None:
        sc = self.sidecar
        if sc is None:
            return
        sess = sc._session
        end_pos = int(self.cur_pos_i32.item())
        for lid in self.engram_layer_ids:
            if lid in self.eng_cpu_prev_comp:
                sess.prev_compressed[lid] = self.eng_cpu_prev_comp[lid].detach().clone()
            else:
                sess.prev_compressed[lid] = self.eng_prev_comp[lid].detach().clone()
            sess.conv_states[lid] = self.eng_conv[lid].detach().clone()
            if self.eng_attn_active.get(lid, False):
                base_p = self._eng_base_pos_host.get(lid, 0)
                keep_start = max(base_p, end_pos - _SESSION_ATTN_WINDOW)
                if end_pos > keep_start:
                    sess.mem_keys[lid] = self.eng_k[lid][keep_start:end_pos].unsqueeze(0).detach().clone()
                    sess.mem_values[lid] = self.eng_v[lid][keep_start:end_pos].unsqueeze(0).detach().clone()
        sc._current_ids = None

    def _prepare_cpu_offload_engram(self, tok_id: int) -> None:
        if not self.eng_cpu_embeds_1:
            return
        raw_cpu = torch.tensor([[tok_id]], dtype=torch.long)
        for lid, dst_gpu in self.eng_cpu_embeds_1.items():
            el = self._get_engram_layer(lid)
            embeds, _, new_prev = el.compute_embeddings(raw_cpu, prev_compressed=self.eng_cpu_prev_comp[lid])
            if new_prev.numel() > 0:
                self.eng_cpu_prev_comp[lid].copy_(new_prev.to("cpu"))
            dst_gpu.copy_(embeds.to(device=self.dev, dtype=torch.bfloat16), non_blocking=self.dev.type == "cuda")

    def step_t1(self, tok_id: int) -> torch.Tensor:
        sc = self.sidecar
        if sc is not None:
            sc._current_ids = None
        self._prepare_cpu_offload_engram(tok_id)
        self.static_ids_1.fill_(tok_id)
        if self.graph_1 is not None:
            self.graph_1.replay()
            h_or_logits = self.graph_out_1
        else:
            h_or_logits = self._forward_graph_prefix(self.static_ids_1)
        assert h_or_logits is not None
        if self.first_cpu_layer == self.num_layers:
            return h_or_logits[0, 0]
        h = self._run_layer_range(h_or_logits, self.static_ids_1, self.first_cpu_layer, self.num_layers)
        self.cur_pos_i32.add_(1)
        u = self.cuda_moe.cuda_rmsnorm_bf16(h, self.backbone.norm_f.weight, _rms_eps(self.backbone.norm_f), self.kernel)
        if u is None:
            u = self.backbone.norm_f(h)
        return self.lm_head(u)[0, 0]


def _get_or_create_runner(
    model: nn.Module,
    backbone: nn.Module,
    lm_head: nn.Linear,
    sidecar: EdamaEngramSidecar | None,
    cuda_moe: Any,
    kernel: Any,
    needed_len: int,
) -> StaticCudaGraphRunner:
    sig = _adapter_signature(model, backbone, sidecar)
    cached = backbone.__dict__.get(_RUNNER_ATTR)
    if cached is not None and cached[0] == sig and cached[1].max_cache_len >= needed_len:
        return cached[1]
    if sidecar is not None:
        sc_cached = sidecar.__dict__.get(_SIDECAR_RUNNER_ATTR)
        if sc_cached is not None and sc_cached[0] == sig and sc_cached[1].max_cache_len >= needed_len:
            backbone.__dict__[_RUNNER_ATTR] = sc_cached
            return sc_cached[1]
        sidecar.__dict__.pop(_SIDECAR_RUNNER_ATTR, None)
        del sc_cached
    backbone.__dict__.pop(_RUNNER_ATTR, None)
    del cached
    min_cap = 4096 if lm_head.weight.device.type == "cuda" else 256
    cap = max(min_cap, 1 << max(1, needed_len - 1).bit_length())
    runner = StaticCudaGraphRunner(model, backbone, lm_head, sidecar, cuda_moe, kernel, max_cache_len=cap)
    entry = (sig, runner)
    backbone.__dict__[_RUNNER_ATTR] = entry
    if sidecar is not None:
        sidecar.__dict__[_SIDECAR_RUNNER_ATTR] = entry
        known = backbone.__dict__.get(_KNOWN_SIDECARS_ATTR)
        if not isinstance(known, weakref.WeakSet):
            known = weakref.WeakSet()
            backbone.__dict__[_KNOWN_SIDECARS_ATTR] = known
        known.add(sidecar)
    return runner


def _build_decode_processors(sampling: Mapping[str, Any], user_processors: Any) -> LogitsProcessorList:
    processors = LogitsProcessorList()
    rep_pen = float(sampling["repetition_penalty"])
    if rep_pen != 1.0:
        processors.append(RepetitionPenaltyLogitsProcessor(penalty=rep_pen))
    if user_processors is not None:
        processors.extend(user_processors)
    if bool(sampling["do_sample"]):
        temperature = float(sampling["temperature"])
        top_k = int(sampling["top_k"])
        top_p = float(sampling["top_p"])
        min_p = float(sampling["min_p"])
        if temperature != 1.0:
            processors.append(TemperatureLogitsWarper(temperature))
        if top_k != 0:
            processors.append(TopKLogitsWarper(top_k=top_k, min_tokens_to_keep=1))
        if top_p < 1.0:
            processors.append(TopPLogitsWarper(top_p=top_p, min_tokens_to_keep=1))
        if min_p > 0.0:
            processors.append(MinPLogitsWarper(min_p=min_p, min_tokens_to_keep=1))
    return processors


@torch.no_grad()
def fast_generate(model: nn.Module, orig_generate: Any, *args: Any, **kwargs: Any) -> Any:
    call_kwargs = dict(kwargs)
    call_args = args
    if call_args and "input_ids" not in call_kwargs:
        call_kwargs["input_ids"] = call_args[0]
        call_args = call_args[1:]
    if call_args or not can_use_fast_generate(model, call_kwargs):
        return orig_generate(*args, **kwargs)

    input_ids: torch.Tensor = call_kwargs["input_ids"]
    attn_mask: torch.Tensor | None = call_kwargs.get("attention_mask")
    max_new_tokens = _resolve_max_new_tokens(model, call_kwargs)
    assert max_new_tokens is not None and max_new_tokens > 1

    sampling = _resolve_sampling_settings(model, call_kwargs)
    do_sample: bool = sampling["do_sample"]
    eos_set: set[int] = sampling["eos_set"]
    processors = _build_decode_processors(sampling, call_kwargs.get("logits_processor"))
    stopping_criteria = call_kwargs.get("stopping_criteria")

    backbone = _unwrap_backbone(model)
    lm_head = _unwrap_lm_head(model)
    assert lm_head is not None
    sidecar = get_attached_engram_sidecar(model)
    cuda_moe = _get_cuda_moe_module()
    assert cuda_moe is not None
    kern = cuda_moe.load_native_cuda_moe()
    assert kern is not None

    dev = input_ids.device
    p_len = int(input_ids.shape[1])
    needed_len = p_len + max_new_tokens + 8

    try:
        runner = _get_or_create_runner(model, backbone, lm_head, sidecar, cuda_moe, kern, needed_len=needed_len)
    except (RuntimeError, torch.cuda.OutOfMemoryError):
        if sidecar is not None:
            sidecar.__dict__.pop(_SIDECAR_RUNNER_ATTR, None)
        invalidate_static_runner(model)
        runner = None
    # The exception traceback can keep the failed capture's buffers alive until the handler exits.
    if runner is None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return orig_generate(*args, **kwargs)

    incoming_cache = call_kwargs.get("cache")
    cache_kw = "cache"
    if incoming_cache is None and "past_key_values" in call_kwargs:
        incoming_cache = call_kwargs.get("past_key_values")
        cache_kw = "past_key_values"
    past_seen = int(incoming_cache.get_seq_length()) if incoming_cache is not None else 0
    prefill_ids = input_ids[:, past_seen:] if (0 < past_seen < p_len) else input_ids

    pf_kwargs: dict[str, Any] = {
        "input_ids": prefill_ids,
        "attention_mask": attn_mask,
        "use_cache": True,
        "logits_to_keep": 1,
    }
    if incoming_cache is not None:
        pf_kwargs[cache_kw] = incoming_cache
    out_pf = model(**pf_kwargs)

    seq_buf = torch.empty((1, p_len + max_new_tokens), dtype=torch.long, device=dev)
    seq_buf[:, :p_len].copy_(input_ids)

    def _emit_step(raw_logits_1d: torch.Tensor, cur_len: int) -> tuple[int, bool]:
        prev_ids = seq_buf[:, :cur_len]
        next_token_logits = raw_logits_1d.unsqueeze(0).to(dtype=torch.float32, copy=True)
        next_token_scores = processors(prev_ids, next_token_logits)
        if do_sample:
            probs = F.softmax(next_token_scores, dim=-1)
            next_token_t = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_token_t = torch.argmax(next_token_scores, dim=-1)

        seq_buf[:, cur_len] = next_token_t
        new_len = cur_len + 1
        tok_id = int(next_token_t.item())

        stopped = False
        if stopping_criteria is not None:
            crit_res = stopping_criteria(seq_buf[:, :new_len], next_token_scores)
            stopped = bool(crit_res.all().item()) if isinstance(crit_res, torch.Tensor) else bool(crit_res)
        if tok_id in eos_set:
            stopped = True
        return tok_id, stopped

    tok0, stopped0 = _emit_step(out_pf.logits[0, -1], p_len)
    cur_len = p_len + 1
    gen_count = 1
    if stopped0 or gen_count >= max_new_tokens:
        if sidecar is not None:
            sidecar._current_ids = None
        return seq_buf[:, :cur_len].clone()

    pf_cache = getattr(out_pf, "cache", None)
    if pf_cache is None:
        pf_cache = getattr(out_pf, "past_key_values", None)
    if pf_cache is None:
        pf_cache = incoming_cache
    assert isinstance(pf_cache, DynamicCache)
    runner.load_from_prefill_cache(pf_cache, prompt_len=p_len)
    del out_pf

    cur_tok = tok0
    while gen_count < max_new_tokens:
        lg_next = runner.step_t1(cur_tok)
        cur_tok, stopped = _emit_step(lg_next, cur_len)
        cur_len += 1
        gen_count += 1
        if stopped:
            break

    runner.sync_to_sidecar_session()
    return seq_buf[:, :cur_len].clone()
