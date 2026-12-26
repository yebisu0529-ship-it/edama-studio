from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from edama_ft.engram import EdamaEngramLayer, EdamaEngramSidecar, _unwrap_backbone
from edama_ft.looped_lora import get_looped_lora_controller
from edama_studio.cuda_moe import (
    NativeCudaMoeKernel,
    cuda_gqa_decode_bf16,
    cuda_mamba2_step_bf16,
    cuda_rmsnorm_bf16,
    load_native_cuda_moe,
)

K_SPEC_DRAFT = 4
T_VERIFY = K_SPEC_DRAFT + 1  # 1 current accepted token + up to 4 draft tokens = 5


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


def _adapter_signature(model: nn.Module, backbone: nn.Module, sidecar: EdamaEngramSidecar | None) -> tuple[Any, ...]:
    ctrl = get_looped_lora_controller(model)
    ctrl_sig: Any = None
    if ctrl is not None:
        first_p = next(ctrl.parameters(), None)
        ctrl_sig = (id(ctrl), ctrl.cfg, first_p.data_ptr() if first_p is not None else 0)

    peft_list: list[Any] = []
    for m in backbone.modules():
        la = getattr(m, "lora_A", None)
        if isinstance(la, (dict, nn.ModuleDict)) and "default" in la:
            peft_list.append(
                (
                    tuple(getattr(m, "active_adapters", ())),
                    bool(getattr(m, "merged", False)),
                    bool(getattr(m, "disable_adapters", False)),
                    la["default"].weight.data_ptr(),
                )
            )
            break
    peft_sig: Any = tuple(peft_list) if peft_list else None

    eng_sig: Any = None
    if sidecar is not None:
        first_ep = next(sidecar.parameters(), None)
        eng_sig = (
            id(sidecar),
            bool(sidecar.cpu_offload),
            tuple(int(k) for k in sidecar.cfg.layer_ids),
            first_ep.data_ptr() if first_ep is not None else 0,
        )
    return (id(backbone), ctrl_sig, peft_sig, eng_sig)


class SuffixNgramSpeculator:
    """Zero-VRAM rolling 3-gram & 2-gram suffix speculator with adaptive acceptance gating."""

    def __init__(self, init_tokens: list[int]) -> None:
        self.tokens: list[int] = []
        self.idx3: dict[tuple[int, int, int], int] = {}
        self.idx2: dict[tuple[int, int], int] = {}
        self._indexed_upto = 0
        self.attempts_2g = 0
        self.ewma_2g = 0.30
        self.extend(init_tokens)

    def extend(self, new_tokens: list[int]) -> None:
        if not new_tokens:
            return
        self.tokens.extend(new_tokens)
        n = len(self.tokens)
        toks = self.tokens
        # Index every n-gram that has at least 1 continuation token after it
        start = max(0, self._indexed_upto - 3)
        for end_pos in range(max(2, start), n):
            if end_pos >= 2:
                self.idx2[(toks[end_pos - 2], toks[end_pos - 1])] = end_pos
            if end_pos >= 3:
                self.idx3[(toks[end_pos - 3], toks[end_pos - 2], toks[end_pos - 1])] = end_pos
        self._indexed_upto = n

    def draft(self, max_k: int = K_SPEC_DRAFT) -> tuple[list[int], int]:
        n = len(self.tokens)
        if n < 3 or max_k <= 0:
            return [], 0
        toks = self.tokens
        pos = self.idx3.get((toks[n - 3], toks[n - 2], toks[n - 1]))
        match_order = 3
        if pos is None or pos >= n:
            # Adaptive 2-gram gating: probe sparsely when cold (<15% EWMA), run full rate when code/patterns hit!
            if self.attempts_2g >= 12 and self.ewma_2g < 0.15 and (n & 3) != 0:
                return [], 0
            pos = self.idx2.get((toks[n - 2], toks[n - 1]))
            match_order = 2
            if pos is None or pos >= n:
                return [], 0

        k = min(max_k, n - pos)
        if k <= 0:
            return [], 0
        return toks[pos : pos + k], match_order

    def record_outcome(self, match_order: int, drafted_k: int, accepted_extra: int) -> None:
        if match_order == 2 and drafted_k > 0:
            self.attempts_2g += drafted_k
            acc_rate = accepted_extra / float(drafted_k)
            self.ewma_2g = 0.80 * self.ewma_2g + 0.20 * acc_rate


def _apply_repetition_penalty_1d(logits: torch.Tensor, seen_ids: torch.Tensor | None, penalty: float) -> torch.Tensor:
    if penalty == 1.0 or seen_ids is None or seen_ids.numel() == 0:
        return logits
    out = logits.clone()
    vals = out.gather(0, seen_ids)
    vals = torch.where(vals < 0, vals * penalty, vals / penalty)
    out.scatter_(0, seen_ids, vals)
    return out


def _build_sampling_probs(
    logits_1d: torch.Tensor,
    seen_ids: torch.Tensor | None,
    repetition_penalty: float,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    lg = _apply_repetition_penalty_1d(logits_1d.float(), seen_ids, repetition_penalty)
    lg = lg / max(temperature, 1e-5)
    if top_k > 0 and top_k < lg.numel():
        kth = torch.topk(lg, top_k)[0][-1]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_lg, sorted_idx = torch.sort(lg, descending=True)
        probs_s = torch.softmax(sorted_lg, dim=-1)
        cum = torch.cumsum(probs_s, dim=-1)
        remove = cum - probs_s > top_p
        sorted_lg = sorted_lg.masked_fill(remove, float("-inf"))
        lg = torch.empty_like(lg).scatter_(0, sorted_idx, sorted_lg)
    return torch.softmax(lg, dim=-1)


class StaticCudaGraphRunner:
    """Captures full-model (or hybrid GPU-prefix) CUDA Graphs for T=1 decode and T=5 lossless verification."""

    def __init__(
        self,
        model: nn.Module,
        backbone: nn.Module,
        lm_head: nn.Linear,
        sidecar: EdamaEngramSidecar | None,
        kernel: NativeCudaMoeKernel,
        max_cache_len: int,
    ) -> None:
        self.model = model
        self.backbone = backbone
        self.lm_head = lm_head
        self.sidecar = sidecar
        self.kernel = kernel
        self.dev = lm_head.weight.device
        self.max_cache_len = int(max_cache_len)
        self.cfg = backbone.config
        self.hidden_size = int(self.cfg.hidden_size)
        self.num_layers = len(backbone.layers)
        self.block_types = [blk.block_type for blk in backbone.layers]

        # Determine contiguous CUDA-graph-safe GPU prefix length (52 on full-GPU 3090; ~36 on hybrid 5070 Ti!)
        self.first_cpu_layer = self.num_layers
        for idx, blk in enumerate(backbone.layers):
            if blk.block_type == "moe":
                ex = blk.mixer.experts
                w_buf = getattr(ex, "up_q2", getattr(ex, "up_packed", None))
                if w_buf is None or w_buf.device.type != "cuda":
                    self.first_cpu_layer = idx
                    break

        self.mamba_indices = [i for i, bt in enumerate(self.block_types) if bt == "linear_attention"]
        self.attn_indices = [i for i, bt in enumerate(self.block_types) if bt == "full_attention"]
        self.mamba_slot = {l_idx: s for s, l_idx in enumerate(self.mamba_indices)}
        self.attn_slot = {l_idx: s for s, l_idx in enumerate(self.attn_indices)}

        n_mamba = len(self.mamba_indices)
        n_attn = len(self.attn_indices)
        m0 = backbone.layers[self.mamba_indices[0]].mixer
        a0 = backbone.layers[self.attn_indices[0]].mixer

        self.m_inter = int(m0.intermediate_size)
        self.m_conv_dim = int(m0.conv_dim)
        self.m_heads = int(m0.num_heads)
        self.m_head_dim = int(m0.head_dim)
        self.m_groups = int(m0.n_groups)
        self.m_ssm_dim = int(m0.ssm_state_size)

        self.a_q_heads = int(self.cfg.num_attention_heads)
        self.a_kv_heads = int(self.cfg.num_key_value_heads)
        self.a_head_dim = int(a0.head_dim)
        self.a_scale = float(a0.scaling)

        # Batched contiguous Mamba state buffers => committing any speculative slot across ALL 23 layers is 2 copies!
        self.all_mamba_conv = torch.zeros((n_mamba, 1, self.m_conv_dim, 4), dtype=torch.bfloat16, device=self.dev)
        self.all_mamba_rec = torch.zeros((n_mamba, 1, self.m_heads, self.m_head_dim, self.m_ssm_dim), dtype=torch.float32, device=self.dev)
        self.all_step_conv = torch.zeros((n_mamba, T_VERIFY, self.m_conv_dim, 4), dtype=torch.bfloat16, device=self.dev)
        self.all_step_rec = torch.zeros((n_mamba, T_VERIFY, self.m_heads, self.m_head_dim, self.m_ssm_dim), dtype=torch.float32, device=self.dev)

        # Pre-align small Mamba parameter vectors once (handles both BF16-materialized and FP32 checkpoints with zero step allocations)
        self.mamba_conv_w: list[torch.Tensor] = []
        self.mamba_conv_b: list[torch.Tensor | None] = []
        self.mamba_A_log: list[torch.Tensor] = []
        self.mamba_D: list[torch.Tensor | None] = []
        self.mamba_dt_bias: list[torch.Tensor | None] = []
        self.mamba_norm_w: list[torch.Tensor] = []
        for l_idx in self.mamba_indices:
            mx = backbone.layers[l_idx].mixer
            cw = mx.conv1d.weight.squeeze(1)
            self.mamba_conv_w.append(cw if (cw.dtype == torch.bfloat16 and cw.is_contiguous()) else cw.to(device=self.dev, dtype=torch.bfloat16).contiguous())
            cb = mx.conv1d.bias
            self.mamba_conv_b.append(None if cb is None else (cb if (cb.dtype == torch.bfloat16 and cb.is_contiguous()) else cb.to(device=self.dev, dtype=torch.bfloat16).contiguous()))
            al = mx.A_log
            self.mamba_A_log.append(al if (al.dtype == torch.float32 and al.is_contiguous()) else al.to(device=self.dev, dtype=torch.float32).contiguous())
            dp = mx.D
            self.mamba_D.append(None if dp is None else (dp if (dp.dtype == torch.float32 and dp.is_contiguous()) else dp.to(device=self.dev, dtype=torch.float32).contiguous()))
            dtb = mx.dt_bias
            self.mamba_dt_bias.append(None if dtb is None else (dtb if (dtb.dtype == torch.float32 and dtb.is_contiguous()) else dtb.to(device=self.dev, dtype=torch.float32).contiguous()))
            nw = mx.norm.weight
            self.mamba_norm_w.append(nw if (nw.dtype == torch.bfloat16 and nw.is_contiguous()) else nw.to(device=self.dev, dtype=torch.bfloat16).contiguous())

        # Static Attention KV caches [n_attn, max_cache_len, kv_heads, head_dim]
        self.all_attn_k = torch.zeros((n_attn, self.max_cache_len, self.a_kv_heads, self.a_head_dim), dtype=torch.bfloat16, device=self.dev)
        self.all_attn_v = torch.zeros((n_attn, self.max_cache_len, self.a_kv_heads, self.a_head_dim), dtype=torch.bfloat16, device=self.dev)
        self.cur_pos_i32 = torch.zeros((1,), dtype=torch.int32, device=self.dev)
        self.eng_min_pos_i32 = torch.zeros((1,), dtype=torch.int32, device=self.dev)
        self.static_cols = torch.arange(self.max_cache_len, dtype=torch.int32, device=self.dev).view(1, 1, 1, self.max_cache_len)
        self.t_offs_1 = torch.zeros((1, 1, 1, 1), dtype=torch.int32, device=self.dev)
        self.t_offs_k = torch.arange(T_VERIFY, dtype=torch.int32, device=self.dev).view(1, 1, T_VERIFY, 1)

        # Engram static buffers (both GPU-resident and CPU-offloaded modes!)
        self.engram_layers: dict[int, EdamaEngramLayer] = {}
        self.eng_prev_comp: dict[int, torch.Tensor] = {}
        self.eng_step_comp: dict[int, torch.Tensor] = {}
        self.eng_conv: dict[int, torch.Tensor] = {}
        self.eng_step_conv: dict[int, torch.Tensor] = {}
        self.eng_k: dict[int, torch.Tensor] = {}
        self.eng_v: dict[int, torch.Tensor] = {}
        self.eng_attn_active: dict[int, bool] = {}
        self.eng_cpu_embeds_1: dict[int, torch.Tensor] = {}
        self.eng_cpu_embeds_k: dict[int, torch.Tensor] = {}
        self.eng_cpu_prev_comp: dict[int, torch.Tensor] = {}

        if sidecar is not None:
            for lid_str, el in sidecar.layers.items():
                lid = int(lid_str)
                el._ensure_device(self.dev)
                self.engram_layers[lid] = el
                pad_k = el.hasher.max_ngram_size - 1
                pad_conv = el.short_conv.pad_len
                engram_dim = int(el.key_proj.in_features)
                self.eng_prev_comp[lid] = torch.full((1, pad_k), el.hasher.compressed_pad_id, dtype=torch.long, device=self.dev)
                self.eng_step_comp[lid] = torch.zeros((1, pad_k + T_VERIFY), dtype=torch.long, device=self.dev)
                self.eng_conv[lid] = torch.zeros((1, self.hidden_size, pad_conv), dtype=torch.bfloat16, device=self.dev)
                self.eng_step_conv[lid] = torch.zeros((1, self.hidden_size, pad_conv + T_VERIFY), dtype=torch.bfloat16, device=self.dev)
                act_flag = float(el.attn_scale.detach().abs().item()) > 0.0
                self.eng_attn_active[lid] = act_flag
                if act_flag:
                    self.eng_k[lid] = torch.zeros((self.max_cache_len, self.hidden_size), dtype=torch.bfloat16, device=self.dev)
                    self.eng_v[lid] = torch.zeros((self.max_cache_len, self.hidden_size), dtype=torch.bfloat16, device=self.dev)
                if el.multi_head_embedding.cpu_offload:
                    self.eng_cpu_embeds_1[lid] = torch.zeros((1, 1, engram_dim), dtype=torch.bfloat16, device=self.dev)
                    self.eng_cpu_embeds_k[lid] = torch.zeros((1, T_VERIFY, engram_dim), dtype=torch.bfloat16, device=self.dev)
                    self.eng_cpu_prev_comp[lid] = torch.full((1, pad_k), el.hasher.compressed_pad_id, dtype=torch.long)

        # Static I/O buffers & captured CUDA Graphs for T=1 and T=T_VERIFY
        self.static_ids_1 = torch.zeros((1, 1), dtype=torch.long, device=self.dev)
        self.static_ids_k = torch.zeros((1, T_VERIFY), dtype=torch.long, device=self.dev)
        self.graph_1: torch.cuda.CUDAGraph | None = None
        self.graph_k: torch.cuda.CUDAGraph | None = None
        self.graph_out_1: torch.Tensor | None = None
        self.graph_out_k: torch.Tensor | None = None
        self._capture_graphs()

    def _engram_forward_static(self, lid: int, h: torch.Tensor, raw_ids: torch.Tensor, is_multi: bool) -> torch.Tensor:
        el = self.engram_layers[lid]
        t_dim = int(raw_ids.shape[1])
        pad_k = el.hasher.max_ngram_size - 1
        pad_conv = el.short_conv.pad_len

        if el.multi_head_embedding.cpu_offload:
            embeds_cast = self.eng_cpu_embeds_k[lid] if is_multi else self.eng_cpu_embeds_1[lid]
        else:
            clamped = raw_ids.clamp(min=0, max=el.hasher.lookup_table.numel() - 1)
            comp = el.hasher.lookup_table[clamped]
            window = torch.cat([self.eng_prev_comp[lid], comp], dim=1)
            if is_multi:
                self.eng_step_comp[lid].copy_(window)
            else:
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
            uni = el.uni_embed(comp)
            embeds_cast = emb + el.uni_proj(uni)

        normed_key = cuda_rmsnorm_bf16(el.key_proj(embeds_cast), el.key_norm.weight, float(el.key_norm.eps), self.kernel)
        if normed_key is None:
            normed_key = el.key_norm(el.key_proj(embeds_cast))
        normed_query = cuda_rmsnorm_bf16(h, el.query_norm.weight, float(el.query_norm.eps), self.kernel)
        if normed_query is None:
            normed_query = el.query_norm(h)

        dot = (normed_key * normed_query).sum(dim=-1, dtype=torch.float32) / math.sqrt(self.hidden_size)
        gate = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid().unsqueeze(-1).to(torch.bfloat16)
        raw_val = el.value_proj(embeds_cast)
        gated_val = gate * raw_val

        gv_norm = cuda_rmsnorm_bf16(gated_val, el.short_conv.norm.weight, float(el.short_conv.norm.eps), self.kernel)
        if gv_norm is None:
            gv_norm = el.short_conv.norm(gated_val)
        x_bct = gv_norm.transpose(1, 2)
        padded = torch.cat([self.eng_conv[lid], x_bct], dim=-1)
        if is_multi:
            self.eng_step_conv[lid].copy_(padded)
        else:
            self.eng_conv[lid].copy_(padded[:, :, -pad_conv:])
        conv_out = el.short_conv.act(el.short_conv.conv(padded)).transpose(1, 2).contiguous()

        delta = (gated_val + conv_out) * el.output_scale.to(torch.bfloat16)

        if self.eng_attn_active[lid]:
            ek = self.eng_k[lid]
            ev = self.eng_v[lid]
            t_offs = self.t_offs_k.view(T_VERIFY) if is_multi else self.t_offs_1.view(1)
            write_idx = (self.cur_pos_i32 + t_offs).clamp(0, self.max_cache_len - 1).long()
            idx_2d = write_idx.unsqueeze(1).expand(-1, self.hidden_size)
            ek.scatter_(0, idx_2d, normed_key[0])
            ev.scatter_(0, idx_2d, raw_val[0])

            q_pos = self.cur_pos_i32.view(1, 1, 1, 1) + (self.t_offs_k if is_multi else self.t_offs_1)
            min_col = torch.maximum(self.eng_min_pos_i32.view(1, 1, 1, 1), q_pos - 2047)
            valid_mask = (self.static_cols <= q_pos) & (self.static_cols >= min_col)
            n_ah = el.num_attn_heads
            ah_dim = self.hidden_size // n_ah
            q_h = normed_query.view(1, t_dim, n_ah, ah_dim).transpose(1, 2)
            k_h = ek.view(1, self.max_cache_len, n_ah, ah_dim).transpose(1, 2)
            v_h = ev.view(1, self.max_cache_len, n_ah, ah_dim).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=valid_mask).transpose(1, 2).reshape(1, t_dim, self.hidden_size)
            delta = delta + attn_out * el.attn_scale.to(torch.bfloat16)

        return h + delta

    def _run_layer_range(self, h: torch.Tensor, raw_ids: torch.Tensor, start_l: int, end_l: int, is_multi: bool) -> torch.Tensor:
        for l_idx in range(start_l, end_l):
            if l_idx in self.engram_layers:
                h = self._engram_forward_static(l_idx, h, raw_ids, is_multi)
            blk = self.backbone.layers[l_idx]
            bt = self.block_types[l_idx]
            if bt == "linear_attention":
                ms = self.mamba_slot[l_idx]
                u = cuda_rmsnorm_bf16(h, blk.norm.weight, float(blk.norm.variance_epsilon), self.kernel)
                proj = blk.mixer.in_proj(u)
                y = cuda_mamba2_step_bf16(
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
                    float(blk.mixer.norm.variance_epsilon),
                    self.kernel,
                    step_conv_out=self.all_step_conv[ms] if is_multi else None,
                    step_rec_out=self.all_step_rec[ms] if is_multi else None,
                )
                h = h + blk.mixer.out_proj(y)
            elif bt == "full_attention":
                aslot = self.attn_slot[l_idx]
                u = cuda_rmsnorm_bf16(h, blk.norm.weight, float(blk.norm.variance_epsilon), self.kernel)
                q = blk.mixer.q_proj(u)
                k = blk.mixer.k_proj(u)
                v = blk.mixer.v_proj(u)
                y = cuda_gqa_decode_bf16(
                    q, k, v,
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
                h = h + blk.mixer.o_proj(y)
            else:
                h = blk(h)
        return h

    def _forward_graph_prefix(self, static_ids: torch.Tensor, is_multi: bool) -> torch.Tensor:
        emb_mod = self.backbone.embeddings
        h = F.embedding(static_ids, emb_mod.weight, emb_mod.padding_idx)
        h = self._run_layer_range(h, static_ids, 0, self.first_cpu_layer, is_multi)
        if self.first_cpu_layer == self.num_layers:
            if not is_multi:
                self.cur_pos_i32.add_(1)
            u = cuda_rmsnorm_bf16(h, self.backbone.norm_f.weight, float(self.backbone.norm_f.variance_epsilon), self.kernel)
            return self.lm_head(u)
        return h

    def _capture_graphs(self) -> None:
        if self.sidecar is not None:
            self.sidecar._current_ids = None
        if self.first_cpu_layer <= 0 or os.environ.get("EDAMA_CUDA_GRAPH", "1").strip() == "0":
            return
        self.cur_pos_i32.fill_(8)
        capture_stream = torch.cuda.Stream(device=self.dev)
        capture_stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            for _ in range(3):
                _ = self._forward_graph_prefix(self.static_ids_1, is_multi=False)
                _ = self._forward_graph_prefix(self.static_ids_k, is_multi=True)
        torch.cuda.current_stream(self.dev).wait_stream(capture_stream)

        g1 = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g1, stream=capture_stream):
            out1 = self._forward_graph_prefix(self.static_ids_1, is_multi=False)

        gk = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(gk, stream=capture_stream):
            outk = self._forward_graph_prefix(self.static_ids_k, is_multi=True)

        torch.cuda.synchronize(self.dev)
        self.graph_1 = g1
        self.graph_k = gk
        self.graph_out_1 = out1
        self.graph_out_k = outk

    def load_from_prefill_cache(self, cache: Any, prompt_len: int) -> None:
        self.cur_pos_i32.fill_(int(prompt_len))
        self.eng_min_pos_i32.fill_(0)
        for ms, l_idx in enumerate(self.mamba_indices):
            cs = cache.get_conv_state(l_idx)
            rs = cache.get_recurrent_state(l_idx)
            self.all_mamba_conv[ms].copy_(cs.to(dtype=torch.bfloat16))
            self.all_mamba_rec[ms].copy_(rs.to(dtype=torch.float32))
        for aslot, l_idx in enumerate(self.attn_indices):
            # DynamicLayer stores keys/values as [1, kv_heads, seq_len, head_dim]
            k_src = cache.layers[l_idx].keys[0].transpose(0, 1)  # [seq_len, kv_heads, head_dim]
            v_src = cache.layers[l_idx].values[0].transpose(0, 1)
            slen = int(k_src.shape[0])
            self.all_attn_k[aslot, :slen].copy_(k_src)
            self.all_attn_v[aslot, :slen].copy_(v_src)

        if self.sidecar is not None:
            sess = self.sidecar._session
            for lid, el in self.engram_layers.items():
                pc = sess.prev_compressed.get(lid)
                if pc is not None:
                    self.eng_prev_comp[lid].copy_(pc.to(self.dev))
                    if lid in self.eng_cpu_prev_comp:
                        self.eng_cpu_prev_comp[lid].copy_(pc.to("cpu"))
                cv = sess.conv_states.get(lid)
                if cv is not None:
                    self.eng_conv[lid].copy_(cv.to(device=self.dev, dtype=torch.bfloat16))
                if self.eng_attn_active[lid]:
                    mk = sess.mem_keys.get(lid)
                    mv = sess.mem_values.get(lid)
                    if mk is not None and mv is not None:
                        mlen = int(mk.shape[1])
                        # Place at [prompt_len - mlen : prompt_len] so cur_pos_i32 aligns!
                        start_p = max(0, int(prompt_len) - mlen)
                        self.eng_min_pos_i32.fill_(int(start_p))
                        self.eng_k[lid][start_p : int(prompt_len)].copy_(mk[0, -int(prompt_len - start_p) :])
                        self.eng_v[lid][start_p : int(prompt_len)].copy_(mv[0, -int(prompt_len - start_p) :])
            self.sidecar._current_ids = None

    def _prepare_cpu_offload_engram(self, token_list: list[int], is_multi: bool) -> dict[int, torch.Tensor]:
        windows_cpu: dict[int, torch.Tensor] = {}
        if not self.eng_cpu_embeds_1:
            return windows_cpu
        raw_cpu = torch.tensor([token_list], dtype=torch.long)
        seq_len = len(token_list)
        for lid, dst_gpu in (self.eng_cpu_embeds_k if is_multi else self.eng_cpu_embeds_1).items():
            el = self.engram_layers[lid]
            lt_cpu = getattr(el, "_lt_cpu_cache", None)
            if lt_cpu is None:
                lt_cpu = el.hasher.lookup_table.to("cpu")
                el._lt_cpu_cache = lt_cpu
                el._mults_cpu_cache = el.hasher.multipliers.to("cpu")
                el._hmods_cpu_cache = el.hasher.head_mods.to("cpu")
                el._offs_cpu_cache = el.multi_head_embedding.offsets.to("cpu")
            comp_cpu = lt_cpu[raw_cpu.clamp(min=0, max=lt_cpu.numel() - 1)]
            pad_k = el.hasher.max_ngram_size - 1
            window = torch.cat([self.eng_cpu_prev_comp[lid], comp_cpu], dim=1)
            windows_cpu[lid] = window
            if not is_multi:
                self.eng_cpu_prev_comp[lid].copy_(window[:, -pad_k:])
            shifts = [window[:, pad_k - k : pad_k - k + seq_len] for k in range(el.hasher.max_ngram_size)]
            all_hashes = []
            mod_offset = 0
            for idx, n in enumerate(range(2, el.hasher.max_ngram_size + 1)):
                mix = shifts[0] * el._mults_cpu_cache[0]
                for k in range(1, n):
                    mix = torch.bitwise_xor(mix, shifts[k] * el._mults_cpu_cache[k])
                mix = torch.bitwise_and(mix, 0x7FFFFFFFFFFFFFFF)
                n_heads = el.hasher.ngram_head_counts[idx]
                for j in range(n_heads):
                    all_hashes.append(torch.remainder(mix, el._hmods_cpu_cache[mod_offset + j]))
                mod_offset += n_heads
            hashes_cpu = torch.stack(all_hashes, dim=-1)
            emb_cpu = el.multi_head_embedding.embedding(hashes_cpu + el._offs_cpu_cache).flatten(start_dim=-2)
            uni_cpu = el.uni_embed(comp_cpu)
            emb_gpu = emb_cpu.to(device=self.dev, dtype=torch.bfloat16, non_blocking=True)
            uni_gpu = uni_cpu.to(device=self.dev, dtype=torch.bfloat16, non_blocking=True)
            dst_gpu.copy_(emb_gpu + el.uni_proj(uni_gpu))
        return windows_cpu

    def step_t1(self, tok_id: int) -> torch.Tensor:
        self._prepare_cpu_offload_engram([tok_id], is_multi=False)
        self.static_ids_1.fill_(tok_id)
        if self.graph_1 is not None:
            self.graph_1.replay()
            h_or_logits = self.graph_out_1
        else:
            h_or_logits = self._forward_graph_prefix(self.static_ids_1, is_multi=False)
        assert h_or_logits is not None
        if self.first_cpu_layer == self.num_layers:
            return h_or_logits[0, 0]
        h = self._run_layer_range(h_or_logits, self.static_ids_1, self.first_cpu_layer, self.num_layers, is_multi=False)
        self.cur_pos_i32.add_(1)
        u = cuda_rmsnorm_bf16(h, self.backbone.norm_f.weight, float(self.backbone.norm_f.variance_epsilon), self.kernel)
        return self.lm_head(u)[0, 0]

    def step_tk(self, tok_ids_5: list[int]) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        win_cpu = self._prepare_cpu_offload_engram(tok_ids_5, is_multi=True)
        t_cpu = torch.tensor([tok_ids_5], dtype=torch.long)
        self.static_ids_k.copy_(t_cpu, non_blocking=True)
        if self.graph_k is not None:
            self.graph_k.replay()
            h_or_logits = self.graph_out_k
        else:
            h_or_logits = self._forward_graph_prefix(self.static_ids_k, is_multi=True)
        assert h_or_logits is not None
        if self.first_cpu_layer == self.num_layers:
            return h_or_logits[0], win_cpu
        h = self._run_layer_range(h_or_logits, self.static_ids_k, self.first_cpu_layer, self.num_layers, is_multi=True)
        u = cuda_rmsnorm_bf16(h, self.backbone.norm_f.weight, float(self.backbone.norm_f.variance_epsilon), self.kernel)
        return self.lm_head(u)[0], win_cpu

    def commit_tk(self, n_accepted: int, win_cpu: dict[int, torch.Tensor]) -> None:
        slot = n_accepted - 1
        self.all_mamba_conv[:, 0].copy_(self.all_step_conv[:, slot])
        self.all_mamba_rec[:, 0].copy_(self.all_step_rec[:, slot])
        self.cur_pos_i32.add_(n_accepted)
        for lid, el in self.engram_layers.items():
            pad_k = el.hasher.max_ngram_size - 1
            pad_conv = el.short_conv.pad_len
            self.eng_conv[lid].copy_(self.eng_step_conv[lid][:, :, n_accepted : n_accepted + pad_conv])
            if lid in win_cpu:
                self.eng_cpu_prev_comp[lid].copy_(win_cpu[lid][:, n_accepted : n_accepted + pad_k])
            else:
                self.eng_prev_comp[lid].copy_(self.eng_step_comp[lid][:, n_accepted : n_accepted + pad_k])


def _get_or_create_runner(
    model: nn.Module,
    backbone: nn.Module,
    lm_head: nn.Linear,
    sidecar: EdamaEngramSidecar | None,
    kernel: NativeCudaMoeKernel,
    needed_len: int,
) -> StaticCudaGraphRunner:
    sig = _adapter_signature(model, backbone, sidecar)
    cached = getattr(backbone, "_edama_static_runner", None)
    if cached is not None:
        old_sig, runner = cached
        if old_sig == sig and runner.max_cache_len >= needed_len:
            return runner
    # Round capacity up to clean power/multiple (min 4096) so graphs rarely reallocate
    cap = max(4096, 1 << (needed_len - 1).bit_length())
    runner = StaticCudaGraphRunner(model, backbone, lm_head, sidecar, kernel, max_cache_len=cap)
    backbone._edama_static_runner = (sig, runner)
    return runner


def can_use_fast_generate(model: nn.Module, kwargs: dict[str, Any]) -> bool:
    if os.environ.get("EDAMA_FAST_DECODE", "1").strip() == "0":
        return False
    if model.training or torch.is_grad_enabled():
        return False
    input_ids = kwargs.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or not input_ids.is_cuda or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        return False
    if not bool(kwargs.get("use_cache", True)):
        return False
    if int(kwargs.get("num_beams", 1) or 1) != 1:
        return False
    if kwargs.get("output_scores") or kwargs.get("output_attentions") or kwargs.get("output_hidden_states") or kwargs.get("return_dict_in_generate"):
        return False
    try:
        backbone = _unwrap_backbone(model)
    except ValueError:
        return False
    lm_head = _unwrap_lm_head(model)
    if lm_head is None or lm_head.weight.dtype != torch.bfloat16:
        return False
    cfg = backbone.config
    if int(getattr(cfg, "ssm_state_size", 0)) != 128 or int(getattr(cfg, "head_dim", 0)) != 128:
        return False
    kern = load_native_cuda_moe()
    return kern is not None and kern.version >= 300


@torch.no_grad()
def fast_generate(model: nn.Module, orig_generate, *args, **kwargs) -> torch.Tensor:
    if args and "input_ids" not in kwargs:
        kwargs = dict(kwargs)
        kwargs["input_ids"] = args[0]
        args = args[1:]
    if args or not can_use_fast_generate(model, kwargs):
        return orig_generate(*args, **kwargs)

    input_ids: torch.Tensor = kwargs["input_ids"]
    attn_mask: torch.Tensor | None = kwargs.get("attention_mask")
    max_new_tokens = int(kwargs.get("max_new_tokens") or 128)
    do_sample = bool(kwargs.get("do_sample", False))
    temperature = float(kwargs.get("temperature", 1.0) or 1.0)
    if temperature <= 0.0:
        do_sample = False
    top_p = float(kwargs.get("top_p", 1.0) or 1.0)
    top_k = int(kwargs.get("top_k", 0) or 0)
    rep_pen = float(kwargs.get("repetition_penalty", 1.0) or 1.0)
    streamer = kwargs.get("streamer")
    stopping_criteria = kwargs.get("stopping_criteria")

    raw_eos = kwargs.get("eos_token_id")
    eos_set: set[int] = set()
    if isinstance(raw_eos, int):
        eos_set.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_set.update(int(x) for x in raw_eos if x is not None)

    backbone = _unwrap_backbone(model)
    lm_head = _unwrap_lm_head(model)
    assert lm_head is not None
    sidecar: EdamaEngramSidecar | None = getattr(backbone, "_edama_active_sidecar", None)
    kern = load_native_cuda_moe()
    assert kern is not None

    dev = input_ids.device
    prompt_list: list[int] = input_ids[0].tolist()
    p_len = len(prompt_list)

    def _select_next(logits_1d: torch.Tensor, all_ids_gpu: torch.Tensor) -> int:
        seen = all_ids_gpu[0] if rep_pen != 1.0 else None
        if not do_sample:
            lg = _apply_repetition_penalty_1d(logits_1d.float(), seen, rep_pen)
            return int(torch.argmax(lg).item())
        probs = _build_sampling_probs(logits_1d, seen, rep_pen, temperature, top_k, top_p)
        return int(torch.multinomial(probs, num_samples=1).item())

    incoming_cache = kwargs.get("cache")
    cache_kw = "cache"
    if incoming_cache is None and "past_key_values" in kwargs:
        incoming_cache = kwargs.get("past_key_values")
        cache_kw = "past_key_values"
    past_seen = (
        int(incoming_cache.get_seq_length())
        if (incoming_cache is not None and hasattr(incoming_cache, "get_seq_length"))
        else 0
    )
    prefill_ids = input_ids[:, past_seen:] if (0 < past_seen < p_len) else input_ids

    # Fast path for max_new_tokens == 1 (e.g. TTFT probe): skip DynamicCache storage when no prefix cache was passed
    if max_new_tokens <= 1:
        if incoming_cache is None:
            out_pf = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, logits_to_keep=1)
        else:
            out_pf = model(
                input_ids=prefill_ids,
                attention_mask=attn_mask,
                use_cache=True,
                logits_to_keep=1,
                **{cache_kw: incoming_cache},
            )
        tok0 = _select_next(out_pf.logits[0, -1], input_ids)
        t_out = torch.cat([input_ids, torch.tensor([[tok0]], dtype=torch.long, device=dev)], dim=1)
        if streamer is not None:
            streamer.put(t_out[0, -1:])
            streamer.end()
        return t_out

    # 1. Prefill prompt (or uncached suffix when HybridPrefixCache supplied incoming_cache!) -> DynamicCache + 1st token
    pf_kwargs: dict[str, Any] = {
        "input_ids": prefill_ids,
        "attention_mask": attn_mask,
        "use_cache": True,
        "logits_to_keep": 1,
    }
    if incoming_cache is not None:
        pf_kwargs[cache_kw] = incoming_cache
    out_pf = model(**pf_kwargs)
    tok0 = _select_next(out_pf.logits[0, -1], input_ids)

    all_ids = list(prompt_list)
    all_ids.append(tok0)
    gen_count = 1
    if streamer is not None:
        streamer.put(torch.tensor([tok0], dtype=torch.long))

    cur_seq_gpu = torch.tensor([all_ids], dtype=torch.long, device=dev)
    if tok0 in eos_set or (stopping_criteria is not None and bool(stopping_criteria(cur_seq_gpu, out_pf.logits[:, -1]))):
        if streamer is not None:
            streamer.end()
        return cur_seq_gpu

    # 2. Load prefill state into StaticCudaGraphRunner
    needed_len = p_len + max_new_tokens + T_VERIFY + 8
    runner = _get_or_create_runner(model, backbone, lm_head, sidecar, kern, needed_len=needed_len)
    pf_cache = getattr(out_pf, "cache", None)
    if pf_cache is None:
        pf_cache = getattr(out_pf, "past_key_values", None)
    if pf_cache is None:
        pf_cache = incoming_cache
    runner.load_from_prefill_cache(pf_cache, prompt_len=p_len)
    del out_pf

    spec_on = os.environ.get("EDAMA_SPEC_DECODE", "1").strip() != "0"
    spec = SuffixNgramSpeculator(all_ids) if spec_on else None
    cur_tok = tok0
    pad_fill = int(kwargs.get("pad_token_id") or 0)

    while gen_count < max_new_tokens:
        rem = max_new_tokens - gen_count
        draft_ids: list[int] = []
        match_order = 0
        if spec is not None and rem >= 2:
            draft_ids, match_order = spec.draft(max_k=min(K_SPEC_DRAFT, rem - 1))

        if len(draft_ids) >= 2:
            k_d = len(draft_ids)
            pack5 = [cur_tok, *draft_ids] + [pad_fill] * (T_VERIFY - 1 - k_d)
            logits_5, win_cpu = runner.step_tk(pack5)

            emitted: list[int] = []
            stop_now = False
            for j in range(k_d + 1):
                lg_j = logits_5[j]
                seen_gpu = torch.tensor(all_ids, dtype=torch.long, device=dev) if rep_pen != 1.0 else None
                if not do_sample:
                    lg_mod = _apply_repetition_penalty_1d(lg_j.float(), seen_gpu, rep_pen)
                    target_tok = int(torch.argmax(lg_mod).item())
                    if j < k_d and target_tok == draft_ids[j]:
                        chosen = target_tok
                    else:
                        chosen = target_tok
                else:
                    probs = _build_sampling_probs(lg_j, seen_gpu, rep_pen, temperature, top_k, top_p)
                    if j < k_d:
                        d_cand = draft_ids[j]
                        p_d = float(probs[d_cand].item())
                        u_rand = float(torch.rand((), device=dev).item())
                        if u_rand < p_d:
                            chosen = d_cand
                        else:
                            probs[d_cand] = 0.0
                            p_sum = float(probs.sum().item())
                            if p_sum > 1e-12:
                                probs.div_(p_sum)
                                chosen = int(torch.multinomial(probs, num_samples=1).item())
                            else:
                                chosen = d_cand
                    else:
                        chosen = int(torch.multinomial(probs, num_samples=1).item())

                emitted.append(chosen)
                all_ids.append(chosen)
                gen_count += 1
                if streamer is not None:
                    streamer.put(torch.tensor([chosen], dtype=torch.long))

                hit_stop = chosen in eos_set
                if not hit_stop and stopping_criteria is not None:
                    cur_seq_gpu = torch.tensor([all_ids], dtype=torch.long, device=dev)
                    hit_stop = bool(stopping_criteria(cur_seq_gpu, lg_j.unsqueeze(0)))
                if hit_stop or gen_count >= max_new_tokens:
                    stop_now = True
                    break
                if j < k_d and chosen != draft_ids[j]:
                    break

            n_acc = len(emitted)
            runner.commit_tk(n_acc, win_cpu)
            if spec is not None:
                spec.record_outcome(match_order, k_d, max(0, n_acc - 1))
                spec.extend(emitted)
            cur_tok = emitted[-1]
            if stop_now:
                break
        else:
            lg_0 = runner.step_t1(cur_tok)
            seen_gpu = torch.tensor([all_ids], dtype=torch.long, device=dev) if rep_pen != 1.0 else input_ids
            next_tok = _select_next(lg_0, seen_gpu)
            all_ids.append(next_tok)
            gen_count += 1
            if streamer is not None:
                streamer.put(torch.tensor([next_tok], dtype=torch.long))
            if spec is not None:
                spec.extend([next_tok])
            cur_tok = next_tok

            if next_tok in eos_set:
                break
            if stopping_criteria is not None:
                cur_seq_gpu = torch.tensor([all_ids], dtype=torch.long, device=dev)
                if bool(stopping_criteria(cur_seq_gpu, lg_0.unsqueeze(0))):
                    break

    if streamer is not None:
        streamer.end()
    return torch.tensor([all_ids], dtype=torch.long, device=dev)
