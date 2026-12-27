"""Opt-in fast decode eligibility, T=1 decode parity, criteria/processor preservation, and non-invasive hotswap."""

from __future__ import annotations

import gc
import sys
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from test_kv_cache import _CacheTok
from transformers import DynamicCache, LogitsProcessor, LogitsProcessorList, NemotronHConfig, NemotronHForCausalLM
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

from edama_ft import looped_lora
from edama_ft.engram import EdamaEngramSidecar, _unwrap_backbone, get_attached_engram_sidecar
from edama_ft.looped_lora import (
    LoopedLoraConfig,
    RankRecurrentCell,
    attach_looped_lora,
    detach_looped_lora,
    save_looped_lora,
)
from edama_ft.schema import ChatTurn, EngramHyperConfig
from edama_studio import fast_decode
from edama_studio.fast_decode import (
    can_use_fast_generate,
    explain_fast_generate_eligibility,
    fast_generate,
    is_cuda_graph_enabled,
    is_fast_decode_enabled,
)
from edama_studio.generation import SamplingParams, collect_chat_completion, stream_chat_events
from edama_studio.kv_cache import HybridPrefixCache, KVCacheConfig
from edama_studio.runtime import RuntimeManager

TURNS_1 = [
    ChatTurn(role="system", content="あなたは古書店の店主、蒼葉セリナです。一人称は「私」。"),
    ChatTurn(role="user", content="銀の懐中時計を預けます。雨の夜の話をして。"),
]
TURNS_2 = TURNS_1 + [
    ChatTurn(role="assistant", content="「確かに銀の懐中時計をお預かりしました。」"),
    ChatTurn(role="user", content="北の灯台で返してください。"),
]


class _FastTestTok(_CacheTok):
    def batch_decode(self, rows: list[list[int]], skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in rows]


@dataclass(frozen=True)
class _MockCudaKernel:
    version: int = 300


def _build_reference_cuda_moe_mock() -> tuple[types.ModuleType, dict[str, int]]:
    counts = {
        "rmsnorm": 0,
        "mamba2_step": 0,
        "gqa_decode": 0,
        "moe_err_norm": 0,
        "moe_epilogue": 0,
        "rank_rec": 0,
    }
    mod = types.ModuleType("edama_studio.cuda_moe")
    kern = _MockCudaKernel(version=300)

    def load_native_cuda_moe(force_rebuild: bool = False) -> _MockCudaKernel:
        return kern

    def cuda_rmsnorm_bf16(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        kernel: Any,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if kernel.version < 300 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return None
        counts["rmsnorm"] += 1
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
        res = ((x.float() * inv_rms) * weight.float()).to(torch.bfloat16)
        if out is not None:
            out.copy_(res)
            return out
        return res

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
        kernel: Any,
        step_conv_out: torch.Tensor | None = None,
        step_rec_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if kernel.version < 300 or ssm_dim != 128 or projected_states.dtype != torch.bfloat16:
            return None
        counts["mamba2_step"] += 1
        p_row = projected_states.reshape(-1, projected_states.shape[-1])[0]
        gate = p_row[:inter_dim]
        x_bc = p_row[inter_dim : inter_dim + conv_dim]
        dt_in = p_row[inter_dim + conv_dim : inter_dim + conv_dim + n_heads]

        window = torch.cat([conv_state[0, :, 1:], x_bc.unsqueeze(-1)], dim=-1)
        conv_acc = (window.float() * conv_weight.float()).sum(dim=-1)
        if conv_bias is not None:
            conv_acc = conv_acc + conv_bias.float()
        conv_out = F.silu(conv_acc).to(torch.bfloat16)
        conv_state[0].copy_(window)

        bc_group_dim = n_groups * ssm_dim
        x_ssm = conv_out[:inter_dim].view(n_heads, head_dim).float()
        b_vec = conv_out[inter_dim : inter_dim + bc_group_dim].view(n_groups, ssm_dim).float()
        c_vec = conv_out[inter_dim + bc_group_dim :].view(n_groups, ssm_dim).float()
        heads_per_group = n_heads // n_groups
        b_h = b_vec.repeat_interleave(heads_per_group, dim=0)
        c_h = c_vec.repeat_interleave(heads_per_group, dim=0)

        a_val = -torch.exp(A_log.float())
        dt_b = dt_bias.float() if dt_bias is not None else 0.0
        dt_val = F.softplus(dt_in.float() + dt_b)
        da = torch.exp(dt_val * a_val)
        new_rec = rec_state[0] * da[:, None, None] + (dt_val[:, None] * x_ssm)[:, :, None] * b_h[:, None, :]
        rec_state[0].copy_(new_rec)

        dot = (new_rec * c_h[:, None, :]).sum(dim=-1)
        d_val = D_param.float()[:, None] if D_param is not None else 0.0
        scan_out = (dot + d_val * x_ssm).to(torch.bfloat16).reshape(inter_dim)

        group_size = inter_dim // n_groups
        gated = (scan_out.float() * F.silu(gate.float())).view(n_groups, group_size)
        inv_rms = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
        normed = (gated * inv_rms).to(torch.bfloat16).float().reshape(inter_dim)
        out = (normed * norm_weight.float()).to(torch.bfloat16)
        return out.view(1, 1, inter_dim) if projected_states.ndim == 3 else out.view(1, inter_dim)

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
        kernel: Any,
    ) -> torch.Tensor | None:
        if kernel.version < 300 or head_dim != 128 or q.dtype != torch.bfloat16:
            return None
        counts["gqa_decode"] += 1
        pos = min(int(cur_pos_i32.item()), max_cache_len - 1)
        k_cache[pos].copy_(k_new.view(n_kv_heads, head_dim))
        v_cache[pos].copy_(v_new.view(n_kv_heads, head_dim))

        q_h = q.view(n_q_heads, head_dim).float() * float(scale)
        groups = n_q_heads // n_kv_heads
        k_valid = k_cache[: pos + 1].permute(1, 0, 2).repeat_interleave(groups, dim=0).float()
        v_valid = v_cache[: pos + 1].permute(1, 0, 2).repeat_interleave(groups, dim=0).float()
        scores = torch.bmm(q_h.unsqueeze(1), k_valid.transpose(1, 2))
        probs = torch.softmax(scores, dim=-1)
        attn = torch.bmm(probs, v_valid).squeeze(1).to(torch.bfloat16).reshape_as(q)
        if advance_pos != 0:
            cur_pos_i32.add_(int(advance_pos))
        return attn

    def cuda_moe_err_norm_mod_bf16(
        h_cur: torch.Tensor,
        h_0: torch.Tensor,
        block_w: torch.Tensor,
        err_w: torch.Tensor,
        err_scale: torch.Tensor,
        eps_block: float,
        eps_err: float,
        kernel: Any,
    ) -> torch.Tensor | None:
        counts["moe_err_norm"] += 1
        u = cuda_rmsnorm_bf16(h_cur, block_w, eps_block, kernel)
        err = cuda_rmsnorm_bf16((h_cur - h_0).to(torch.bfloat16), err_w, eps_err, kernel)
        assert u is not None and err is not None
        return (u + err_scale.to(torch.bfloat16) * err).to(torch.bfloat16)

    def cuda_moe_rec_epilogue_bf16(
        h_cur: torch.Tensor,
        shared_delta: torch.Tensor | None,
        assoc_delta: torch.Tensor,
        shared_gate: torch.Tensor | None,
        scaling: float,
        kernel: Any,
    ) -> torch.Tensor | None:
        counts["moe_epilogue"] += 1
        out = h_cur
        if shared_delta is not None and shared_gate is not None:
            out = out + torch.tanh(shared_gate).to(torch.bfloat16) * shared_delta
        return (out + (assoc_delta.float() * float(scaling)).to(torch.bfloat16)).to(torch.bfloat16)

    def cuda_rank_recurrent_bf16(
        z: torch.Tensor,
        step_ptrs: tuple[int, ...],
        n_steps: int,
        eps: float,
        kernel: Any,
    ) -> torch.Tensor | None:
        counts["rank_rec"] += 1
        return None

    mod.load_native_cuda_moe = load_native_cuda_moe  # type: ignore[attr-defined]
    mod.cuda_rmsnorm_bf16 = cuda_rmsnorm_bf16  # type: ignore[attr-defined]
    mod.cuda_mamba2_step_bf16 = cuda_mamba2_step_bf16  # type: ignore[attr-defined]
    mod.cuda_gqa_decode_bf16 = cuda_gqa_decode_bf16  # type: ignore[attr-defined]
    mod.cuda_moe_err_norm_mod_bf16 = cuda_moe_err_norm_mod_bf16  # type: ignore[attr-defined]
    mod.cuda_moe_rec_epilogue_bf16 = cuda_moe_rec_epilogue_bf16  # type: ignore[attr-defined]
    mod.cuda_rank_recurrent_bf16 = cuda_rank_recurrent_bf16  # type: ignore[attr-defined]
    return mod, counts


def _build_fast_eligible_bf16_model(vocab_size: int, seed: int = 19) -> NemotronHForCausalLM:
    cfg = NemotronHConfig(
        vocab_size=vocab_size,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        layers_block_type=["mamba", "moe", "attention", "moe"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        mamba_num_heads=2,
        mamba_head_dim=64,
        n_groups=1,
        ssm_state_size=128,
        expand=1,
        chunk_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        n_shared_experts=1,
        mlp_hidden_act="relu2",
        experts_implementation="eager",
    )
    torch.manual_seed(seed)
    model = NemotronHForCausalLM(cfg).to(dtype=torch.bfloat16)
    for mod in model.modules():
        if mod.__class__.__name__ == "NemotronHTopkRouter":
            mod.weight.data = mod.weight.data.float()
            mod.e_score_correction_bias.data = mod.e_score_correction_bias.float()
        elif hasattr(mod, "A_log"):
            mod.A_log.data = mod.A_log.data.float()
            mod.D.data = mod.D.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
    with torch.no_grad():
        model.lm_head.weight[:8] = 0.0
    return model.eval()


def _build_sidecar_128(tok: _FastTestTok, *, cpu_offload: bool = False, attn_scale: float = 0.0) -> EdamaEngramSidecar:
    torch.manual_seed(29)
    ecfg = EngramHyperConfig(
        tokenizer_name_or_path="tiny-128",
        layer_ids=(0, 1),
        hidden_size=128,
        max_ngram_size=3,
        n_embed_per_ngram=32,
        n_head_per_ngram=4,
        engram_vocab_size=(128, 128),
        kernel_size=4,
        pad_id=0,
        vocab_size=len(tok),
    )
    sidecar = EdamaEngramSidecar.from_tokenizer(ecfg, tokenizer=tok, cpu_offload=cpu_offload)
    sidecar.move_to_device("cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        for layer in sidecar.layers.values():
            layer.output_scale.data.fill_(0.35)
            layer.attn_scale.data.fill_(attn_scale)
            nn.init.normal_(layer.uni_proj.weight, mean=0.0, std=0.05)
            nn.init.normal_(layer.short_conv.conv.weight, mean=0.0, std=0.12)
    return sidecar.eval()


@pytest.fixture(scope="module")
def tok() -> _FastTestTok:
    return _FastTestTok()


def _enable_mock_fast_decode(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    mock_mod, counts = _build_reference_cuda_moe_mock()
    monkeypatch.setenv("EDAMA_FAST_DECODE", "1")
    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")
    monkeypatch.setenv("EDAMA_CUDA_GRAPH", "1")
    monkeypatch.setattr(fast_decode, "_is_fast_decode_device", lambda _dev: True)
    monkeypatch.setattr(fast_decode, "_get_cuda_moe_module", lambda: mock_mod)
    monkeypatch.setattr(looped_lora, "_load_cuda_moe_bindings", lambda: mock_mod)
    return counts


def test_default_path_stays_off_never_patches_generate_and_tolerates_missing_cuda_bindings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tok: _FastTestTok,
) -> None:
    monkeypatch.delenv("EDAMA_FAST_DECODE", raising=False)
    monkeypatch.delenv("EDAMA_GPU_MOE_BACKEND", raising=False)
    monkeypatch.delenv("EDAMA_CUDA_GRAPH", raising=False)
    monkeypatch.setitem(sys.modules, "edama_studio.cuda_moe", None)

    assert not is_fast_decode_enabled()
    model = _build_fast_eligible_bf16_model(len(tok))
    ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) == "opt_in_disabled"

    monkeypatch.setenv("EDAMA_FAST_DECODE", "1")
    assert not is_fast_decode_enabled()
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) == "opt_in_disabled"

    monkeypatch.delenv("EDAMA_FAST_DECODE", raising=False)
    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")
    assert not is_fast_decode_enabled()

    mgr = RuntimeManager(work_dir=tmp_path / "work_default")
    mgr.attach_preloaded_model(model, tok, model_id="tiny-default")
    assert "generate" not in model.__dict__, "RuntimeManager must not replace model.generate on the instance"

    res = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, max_new_tokens=6, temperature=0.0))
    assert len(res["content"]) > 0 and res["stats"]["completion_tokens"] == 6
    assert "generate" not in model.__dict__
    assert not hasattr(_unwrap_backbone(model), "_edama_static_runner")


def test_fast_generate_eligibility_guards_reject_incompatible_inputs(
    monkeypatch: pytest.MonkeyPatch,
    tok: _FastTestTok,
) -> None:
    model = _build_fast_eligible_bf16_model(len(tok))
    ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    mock_mod, _ = _build_reference_cuda_moe_mock()
    monkeypatch.setenv("EDAMA_FAST_DECODE", "1")
    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")
    monkeypatch.setenv("EDAMA_CUDA_GRAPH", "1")
    monkeypatch.setattr(fast_decode, "_get_cuda_moe_module", lambda: mock_mod)

    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) == "invalid_input_ids"

    monkeypatch.setattr(fast_decode, "_is_fast_decode_device", lambda _dev: True)
    assert can_use_fast_generate(model, {"input_ids": ids, "max_new_tokens": 4})

    monkeypatch.setenv("EDAMA_CUDA_GRAPH", "0")
    assert not is_cuda_graph_enabled()
    assert not is_fast_decode_enabled()
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) == "cuda_graph_disabled"
    monkeypatch.setenv("EDAMA_CUDA_GRAPH", "1")

    assert explain_fast_generate_eligibility(model, {"input_ids": ids}) == "missing_max_new_tokens"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": None}) == "missing_max_new_tokens"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 1}) == "single_token_request"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4, "streamer": object()}) == "external_streamer_present"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4, "bad_words_ids": [[1]]}) == "unsupported_kwargs"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4, "num_beams": 2}) == "unsupported_beam_or_batch"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4, "output_scores": True}) == "unsupported_output_flags"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4, "return_dict_in_generate": True}) == "unsupported_output_flags"
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4, "use_cache": False}) == "cache_disabled"
    assert explain_fast_generate_eligibility(
        model,
        {"input_ids": ids, "attention_mask": torch.tensor([[0, 1, 1, 1]]), "max_new_tokens": 4},
    ) == "masked_padding_present"

    full_cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model(input_ids=ids, use_cache=True, cache=full_cache)
    assert explain_fast_generate_eligibility(
        model,
        {"input_ids": ids, "max_new_tokens": 4, "cache": full_cache},
    ) == "incompatible_cache_length"

    model.train()
    try:
        assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) == "model_training"
    finally:
        model.eval()

    active_attn_sidecar = _build_sidecar_128(tok, attn_scale=0.25)
    with active_attn_sidecar.attach(model):
        assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) is None
        active_attn_sidecar.train()
        try:
            assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) == "sidecar_training"
        finally:
            active_attn_sidecar.eval()

    monkeypatch.setattr(fast_decode, "_get_cuda_moe_module", lambda: None)
    assert explain_fast_generate_eligibility(model, {"input_ids": ids, "max_new_tokens": 4}) == "cuda_bindings_missing"


def test_graph_growth_releases_both_allocations_before_retry(monkeypatch, tok):
    import weakref

    _enable_mock_fast_decode(monkeypatch)
    model = _build_fast_eligible_bf16_model(len(tok))
    backbone = _unwrap_backbone(model)
    old = nn.Module()
    old.max_cache_len = 8
    old_ref = weakref.ref(old)
    backbone.__dict__["_edama_static_runner"] = (fast_decode._adapter_signature(model, backbone, None), old)
    del old
    events = []
    partial_ref = None

    def fail_capture(*args, **kwargs):
        nonlocal partial_ref
        events.append(("capture", old_ref() is None))
        partial = torch.empty(32)
        partial_ref = weakref.ref(partial)
        raise torch.cuda.OutOfMemoryError("simulated graph growth")

    def fallback(**kwargs):
        events.append(("retry", partial_ref is not None and partial_ref() is None))
        assert not hasattr(backbone, "_edama_static_runner")
        return kwargs["input_ids"]

    monkeypatch.setattr(fast_decode, "StaticCudaGraphRunner", fail_capture)
    ids = torch.tensor([[10, 11, 12, 13]])
    assert fast_generate(model, fallback, input_ids=ids, max_new_tokens=20) is ids
    assert events == [("capture", True), ("retry", True)]


def test_fast_decode_t1_parity_with_processors_seed_stop_and_hybrid_split(
    monkeypatch: pytest.MonkeyPatch,
    tok: _FastTestTok,
) -> None:
    from edama_studio.fast_decode import StaticCudaGraphRunner, _unwrap_lm_head
    from edama_studio.generation import build_generation_prompt

    model = _build_fast_eligible_bf16_model(len(tok))
    backbone = _unwrap_backbone(model)
    lm_head = _unwrap_lm_head(model)
    assert lm_head is not None

    prompt_text, _ = build_generation_prompt(TURNS_1, tok)
    prompt_ids = tok(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    mock_mod, _ = _build_reference_cuda_moe_mock()

    with torch.no_grad():
        ref_cache = DynamicCache(config=model.config)
        out_pf = model(input_ids=prompt_ids, use_cache=True, cache=ref_cache, logits_to_keep=1)
        runner = StaticCudaGraphRunner(
            model,
            backbone,
            lm_head,
            None,
            mock_mod,
            mock_mod.load_native_cuda_moe(),
            max_cache_len=256,
        )
        runner.load_from_prefill_cache(ref_cache, prompt_len=int(prompt_ids.shape[1]))

        cur_tok = int(out_pf.logits[0, -1].argmax().item())
        top1_matches = 1
        max_abs_err = 0.0
        max_rel_l2 = 0.0
        for _ in range(13):
            lg_fast = runner.step_t1(cur_tok).float()
            lg_ref = model(
                input_ids=torch.tensor([[cur_tok]], dtype=torch.long),
                use_cache=True,
                cache=ref_cache,
                logits_to_keep=1,
            ).logits[0, -1].float()
            diff = (lg_fast - lg_ref).abs()
            max_abs_err = max(max_abs_err, float(diff.max().item()))
            rel_l2 = float(torch.linalg.vector_norm(lg_fast - lg_ref).item()) / max(
                1e-6, float(torch.linalg.vector_norm(lg_ref).item())
            )
            max_rel_l2 = max(max_rel_l2, rel_l2)
            ref_top2 = lg_ref.topk(2)
            ref_best = int(ref_top2.indices[0].item())
            fast_best = int(lg_fast.argmax().item())
            if fast_best == ref_best:
                top1_matches += 1
            else:
                margin = float((ref_top2.values[0] - ref_top2.values[1]).item())
                assert margin <= 1e-2, f"top-1 disagreed outside BF16 1-ULP margin ({margin})"
            cur_tok = ref_best

    assert max_abs_err <= 1e-2, f"per-step full-vocab max abs diff too large ({max_abs_err})"
    assert max_rel_l2 <= 1.5e-2, f"per-step full-vocab relative L2 diff too large ({max_rel_l2})"
    assert top1_matches >= 13, f"expected >=13/14 teacher-forced top-1 matches, got {top1_matches}"

    counts = _enable_mock_fast_decode(monkeypatch)
    fast_res = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, max_new_tokens=14, temperature=0.0))
    fast_again = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, max_new_tokens=14, temperature=0.0))
    assert "generate" not in model.__dict__
    assert fast_res["content"] == fast_again["content"]
    assert fast_res["stats"]["completion_tokens"] == 14
    assert counts["mamba2_step"] > 0 and counts["gqa_decode"] > 0 and counts["rmsnorm"] > 0
    _, cached_runner = getattr(backbone, "_edama_static_runner")
    assert cached_runner.first_cpu_layer == len(backbone.layers)

    penalized_sampling = SamplingParams(
        max_new_tokens=14,
        temperature=0.0,
        repetition_penalty=1.25,
        presence_penalty=1.2,
        frequency_penalty=0.8,
        dry_multiplier=1.0,
        dry_allowed_length=1,
    )
    fast_pen = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, sampling=penalized_sampling))
    fast_pen_again = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, sampling=penalized_sampling))
    assert fast_pen["content"] == fast_pen_again["content"]
    assert fast_pen["content"] != fast_res["content"], "penalty processors must take effect in fast decode"

    seeded_42 = SamplingParams(max_new_tokens=12, temperature=1.1, top_k=12, top_p=0.92, min_p=0.05, seed=42)
    seeded_43 = SamplingParams(max_new_tokens=12, temperature=1.1, top_k=12, top_p=0.92, min_p=0.05, seed=43)
    rng_before = torch.random.get_rng_state()
    fast_s42_a = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, sampling=seeded_42))
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    fast_s42_b = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, sampling=seeded_42))
    fast_s43 = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, sampling=seeded_43))
    assert fast_s42_a["content"] == fast_s42_b["content"] != fast_s43["content"]
    assert torch.equal(torch.random.get_rng_state(), rng_before)

    stop_piece = fast_res["content"][5:7]
    cut_at = fast_res["content"].index(stop_piece)
    stopped_res = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_1, max_new_tokens=14, temperature=0.0, stop=(stop_piece,))
    )
    assert stopped_res["content"] == fast_res["content"][:cut_at].strip()
    assert stopped_res["stats"]["finish_reason"] == "stop"
    assert stopped_res["stats"]["completion_tokens"] == cut_at + len(stop_piece)

    fast_decode.invalidate_static_runner(model)
    monkeypatch.setattr(
        fast_decode,
        "_layer_is_device_resident",
        lambda blk, _dev: blk is not backbone.layers[3],
    )
    hybrid_res = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, max_new_tokens=14, temperature=0.0))
    _, hybrid_runner = getattr(backbone, "_edama_static_runner")
    assert hybrid_runner.first_cpu_layer == 3, "hybrid split must place layer 3 in the CPU tail"
    assert hybrid_res["content"] == fast_res["content"]
    fast_decode.invalidate_static_runner(model)


def test_single_token_and_eos_invoke_stopping_criteria_once_per_token(
    monkeypatch: pytest.MonkeyPatch,
    tok: _FastTestTok,
) -> None:
    counts = _enable_mock_fast_decode(monkeypatch)
    model = _build_fast_eligible_bf16_model(len(tok))

    class _CountingCriteria(StoppingCriteria):
        def __init__(self) -> None:
            self.seen_lengths: list[int] = []
            self.seen_last_tokens: list[int] = []

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
            self.seen_lengths.append(int(input_ids.shape[1]))
            self.seen_last_tokens.append(int(input_ids[0, -1].item()))
            return False

    class _ForceSequenceProcessor(LogitsProcessor):
        def __init__(self, prompt_len: int, forced_ids: list[int]) -> None:
            self.prompt_len = prompt_len
            self.forced_ids = forced_ids

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            step = int(input_ids.shape[1]) - self.prompt_len
            if 0 <= step < len(self.forced_ids):
                out = torch.full_like(scores, -1e9)
                out[:, self.forced_ids[step]] = 1e4
                return out
            return scores

    one_res = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, max_new_tokens=1, temperature=0.0))
    assert one_res["stats"]["completion_tokens"] == 1, "single-token fallback must record 1 token"
    assert len(one_res["content"]) == 1, "single-token fallback must emit non-empty text"
    assert counts["mamba2_step"] == 0

    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eot_id = tok.convert_tokens_to_ids("<|endoftext|>")
    prompt_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)

    for eos_tok in (im_end_id, eot_id):
        crit_first = _CountingCriteria()
        out_first = fast_generate(
            model,
            model.generate,
            input_ids=prompt_ids,
            max_new_tokens=8,
            do_sample=False,
            eos_token_id=[im_end_id, eot_id],
            logits_processor=LogitsProcessorList([_ForceSequenceProcessor(4, [eos_tok])]),
            stopping_criteria=StoppingCriteriaList([crit_first]),
        )
        assert int(out_first.shape[1]) == 5
        assert crit_first.seen_lengths == [5], "first-token EOS must invoke stopping_criteria once"
        assert crit_first.seen_last_tokens == [eos_tok]

    bias = torch.full((len(tok),), -1e4, dtype=torch.bfloat16)
    bias[im_end_id] = 1e4
    hook = model.lm_head.register_forward_hook(lambda _m, _a, out: out + bias)
    try:
        eos_res = collect_chat_completion(stream_chat_events(model, tok, TURNS_1, max_new_tokens=12, temperature=0.0))
    finally:
        hook.remove()
    assert eos_res["content"] == ""
    assert eos_res["stats"]["completion_tokens"] == 1, "stream_chat_events must count first-token EOS"
    assert eos_res["stats"]["finish_reason"] == "stop"

    tok_a = tok.convert_tokens_to_ids("あ")
    tok_i = tok.convert_tokens_to_ids("い")
    crit_mid = _CountingCriteria()
    out_mid = fast_generate(
        model,
        model.generate,
        input_ids=prompt_ids,
        max_new_tokens=8,
        do_sample=False,
        eos_token_id=[im_end_id, eot_id],
        logits_processor=LogitsProcessorList([_ForceSequenceProcessor(4, [tok_a, tok_i, im_end_id])]),
        stopping_criteria=StoppingCriteriaList([crit_mid]),
    )
    assert counts["mamba2_step"] > 0
    assert out_mid[0, 4:].tolist() == [tok_a, tok_i, im_end_id]
    assert crit_mid.seen_lengths == [5, 6, 7], "decode-step EOS must invoke stopping_criteria once per emitted token"
    assert crit_mid.seen_last_tokens == [tok_a, tok_i, im_end_id]

    crit_len = _CountingCriteria()
    out_len = fast_generate(
        model,
        model.generate,
        input_ids=prompt_ids,
        max_new_tokens=5,
        do_sample=False,
        eos_token_id=[im_end_id],
        stopping_criteria=StoppingCriteriaList([crit_len]),
    )
    assert int(out_len.shape[1]) == 9
    assert crit_len.seen_lengths == [5, 6, 7, 8, 9], "length cutoff must invoke stopping_criteria on the last token"
    fast_decode.invalidate_static_runner(model)


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_prefix_cache_and_engram_sidecar_parity_under_fast_decode(
    monkeypatch: pytest.MonkeyPatch,
    tok: _FastTestTok,
    cpu_offload: bool,
) -> None:
    model = _build_fast_eligible_bf16_model(len(tok))
    sidecar = _build_sidecar_128(tok, cpu_offload=cpu_offload, attn_scale=0.0)
    monkeypatch.delenv("EDAMA_FAST_DECODE", raising=False)
    monkeypatch.delenv("EDAMA_GPU_MOE_BACKEND", raising=False)

    ref_cache = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True, prefill_chunk_tokens=9))
    ref_t1 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_1, max_new_tokens=8, temperature=0.0, sidecar=sidecar, prefix_cache=ref_cache)
    )
    ref_t2 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_2, max_new_tokens=8, temperature=0.0, sidecar=sidecar, prefix_cache=ref_cache)
    )

    counts = _enable_mock_fast_decode(monkeypatch)
    cache = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True, prefill_chunk_tokens=9))
    got_t1 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_1, max_new_tokens=8, temperature=0.0, sidecar=sidecar, prefix_cache=cache)
    )
    assert got_t1["content"] == ref_t1["content"]
    assert got_t1["stats"]["kv_cache"]["prefix_hit_tokens"] == 0
    assert counts["mamba2_step"] > 0

    got_t2 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_2, max_new_tokens=8, temperature=0.0, sidecar=sidecar, prefix_cache=cache)
    )
    assert got_t2["content"] == ref_t2["content"]
    assert got_t2["stats"]["kv_cache"]["prefix_hit_tokens"] > 0
    assert get_attached_engram_sidecar(model) is None
    fast_decode.invalidate_static_runner(model)


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_active_2048_engram_attention_runs_fast_decode_preserving_exact_window_parity(
    monkeypatch: pytest.MonkeyPatch,
    tok: _FastTestTok,
    cpu_offload: bool,
) -> None:
    model = _build_fast_eligible_bf16_model(len(tok))
    sidecar_attn = _build_sidecar_128(tok, cpu_offload=cpu_offload, attn_scale=0.30)
    monkeypatch.delenv("EDAMA_FAST_DECODE", raising=False)
    monkeypatch.delenv("EDAMA_GPU_MOE_BACKEND", raising=False)

    ref_cache = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True, prefill_chunk_tokens=7))
    baseline_t1 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_1, max_new_tokens=6, temperature=0.0, sidecar=sidecar_attn, prefix_cache=ref_cache)
    )
    baseline_t2 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_2, max_new_tokens=8, temperature=0.0, sidecar=sidecar_attn, prefix_cache=ref_cache)
    )

    counts = _enable_mock_fast_decode(monkeypatch)
    cache = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True, prefill_chunk_tokens=7))
    got_t1 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_1, max_new_tokens=6, temperature=0.0, sidecar=sidecar_attn, prefix_cache=cache)
    )
    assert got_t1["content"] == baseline_t1["content"]
    assert counts["mamba2_step"] > 0, "active EngramEdit attention must run through StaticCudaGraphRunner"
    assert not hasattr(_unwrap_backbone(model), "_edama_static_runner")
    runner_t1 = sidecar_attn.__dict__.get("_edama_sidecar_runner")
    assert runner_t1 is not None

    mamba_after_t1 = counts["mamba2_step"]
    got_t2 = collect_chat_completion(
        stream_chat_events(model, tok, TURNS_2, max_new_tokens=8, temperature=0.0, sidecar=sidecar_attn, prefix_cache=cache)
    )
    assert got_t2["content"] == baseline_t2["content"]
    assert got_t2["stats"]["kv_cache"]["prefix_hit_tokens"] > 0
    assert counts["mamba2_step"] > mamba_after_t1
    assert sidecar_attn.__dict__.get("_edama_sidecar_runner") is runner_t1, "runner must be reused across turns without recapture"
    assert not hasattr(_unwrap_backbone(model), "_edama_static_runner")
    fast_decode.invalidate_static_runner(model)
    assert "_edama_sidecar_runner" not in sidecar_attn.__dict__


def test_engram_attention_2048_window_rollover_parity_and_zero_leak_gc(
    monkeypatch: pytest.MonkeyPatch,
    tok: _FastTestTok,
) -> None:
    model = _build_fast_eligible_bf16_model(len(tok))
    backbone = _unwrap_backbone(model)
    sidecar = _build_sidecar_128(tok, cpu_offload=False, attn_scale=0.35)
    sd_keys_before = set(sidecar.state_dict().keys())

    # Prompt > 2048 tokens so prefill trims session.mem_keys to 2048 and decode slides the left window edge each step.
    torch.manual_seed(77)
    long_prompt = torch.randint(10, len(tok) - 2, (1, 2052), dtype=torch.long)

    monkeypatch.delenv("EDAMA_FAST_DECODE", raising=False)
    monkeypatch.delenv("EDAMA_GPU_MOE_BACKEND", raising=False)
    with sidecar.attach(model), torch.no_grad():
        sidecar.reset_state()
        ref_ids = model.generate(input_ids=long_prompt, max_new_tokens=6, do_sample=False, use_cache=True)
        ref_mem_k0 = sidecar._session.mem_keys[0].clone()
        ref_mem_v0 = sidecar._session.mem_values[0].clone()
    assert int(ref_mem_k0.shape[1]) == 2048

    counts = _enable_mock_fast_decode(monkeypatch)
    with sidecar.attach(model), torch.no_grad():
        sidecar.reset_state()
        got_ids = fast_generate(model, model.generate, input_ids=long_prompt, max_new_tokens=6, do_sample=False, use_cache=True)
        got_mem_k0 = sidecar._session.mem_keys[0].clone()
        got_mem_v0 = sidecar._session.mem_values[0].clone()
        runner_ref = weakref.ref(backbone.__dict__["_edama_static_runner"][1])

    assert counts["mamba2_step"] > 0
    assert torch.equal(got_ids, ref_ids)
    assert int(got_mem_k0.shape[1]) == 2048
    assert torch.allclose(got_mem_k0.float(), ref_mem_k0.float(), atol=1e-2)
    assert torch.allclose(got_mem_v0.float(), ref_mem_v0.float(), atol=1e-2)
    assert set(sidecar.state_dict().keys()) == sd_keys_before
    assert not hasattr(backbone, "_edama_static_runner")

    sidecar_ref = weakref.ref(sidecar)
    del sidecar
    gc.collect()
    assert sidecar_ref() is None, "backbone must not keep detached sidecar alive"
    assert runner_ref() is None, "dropping detached sidecar must release its cached runner"


def test_engram_attachment_does_not_pollute_state_dict_or_parameters_and_rank_cell_validates_shapes(
    monkeypatch: pytest.MonkeyPatch,
    tok: _FastTestTok,
) -> None:
    counts = _enable_mock_fast_decode(monkeypatch)
    model = _build_fast_eligible_bf16_model(len(tok))
    backbone = _unwrap_backbone(model)
    sidecar = _build_sidecar_128(tok, cpu_offload=False, attn_scale=0.0)

    sd_keys_before = set(model.state_dict().keys())
    param_names_before = [n for n, _ in model.named_parameters()]
    buffer_names_before = [n for n, _ in model.named_buffers()]
    mod_names_before = [n for n, _ in model.named_modules()]
    bb_submodules_before = set(backbone._modules.keys())

    with sidecar.attach(model):
        assert get_attached_engram_sidecar(model) is sidecar
        assert set(model.state_dict().keys()) == sd_keys_before, "attached sidecar must not enter model.state_dict()"
        assert [n for n, _ in model.named_parameters()] == param_names_before, "attached sidecar must not enter model.named_parameters()"
        assert [n for n, _ in model.named_buffers()] == buffer_names_before
        assert [n for n, _ in model.named_modules()] == mod_names_before
        assert set(backbone._modules.keys()) == bb_submodules_before
        fast_generate(model, model.generate, input_ids=torch.tensor([[10, 11, 12, 13]]), max_new_tokens=4, do_sample=False)
        assert hasattr(backbone, "_edama_static_runner")
        assert set(model.state_dict().keys()) == sd_keys_before

    assert get_attached_engram_sidecar(model) is None
    assert set(model.state_dict().keys()) == sd_keys_before
    assert [n for n, _ in model.named_parameters()] == param_names_before
    assert set(backbone._modules.keys()) == bb_submodules_before
    assert not hasattr(backbone, "_edama_static_runner")

    rc = RankRecurrentCell(rank=16, num_extra_loops=2).to(dtype=torch.bfloat16).eval()
    nn.init.normal_(rc.steps[0][2].weight, 0.0, 0.1)
    nn.init.normal_(rc.steps[1][2].weight, 0.0, 0.1)
    z = torch.randn(3, 16, dtype=torch.bfloat16)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    z_fake_cuda = z.as_subclass(_FakeCudaTensor)
    before_rank_calls = counts["rank_rec"]
    with torch.no_grad():
        out_matched = rc(z_fake_cuda)
    assert counts["rank_rec"] == before_rank_calls + 1
    assert out_matched.shape == (3, 16)

    rc.steps[1][2].weight = nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16))
    with torch.no_grad():
        with pytest.raises(RuntimeError):
            _ = rc(z_fake_cuda)
    assert counts["rank_rec"] == before_rank_calls + 1, "mismatched pw.shape must skip raw pointer CUDA kernel"

    class _BroadcastNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, 16, dtype=torch.bfloat16))
            self.eps = 1e-5

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x.float() * inv_rms).to(x.dtype) * self.weight

    rc_bad_norm = RankRecurrentCell(rank=16, num_extra_loops=1).to(dtype=torch.bfloat16).eval()
    rc_bad_norm.steps[0][0] = _BroadcastNorm()
    with torch.no_grad():
        out_fallback = rc_bad_norm(z_fake_cuda)
    assert counts["rank_rec"] == before_rank_calls + 1, "mismatched nw.shape must skip raw pointer CUDA kernel"
    assert out_fallback.shape == (3, 16)


def test_runner_invalidation_on_detach_hotswap_engram_edit_unload_and_autograd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tok: _FastTestTok,
) -> None:
    counts = _enable_mock_fast_decode(monkeypatch)
    base_model = _build_fast_eligible_bf16_model(len(tok))
    backbone = _unwrap_backbone(base_model)

    peft_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["in_proj", "q_proj", "v_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    lora_dir = tmp_path / "lora_looped"
    peft_tmp = get_peft_model(_build_fast_eligible_bf16_model(len(tok)), peft_cfg)
    ctrl_tmp = attach_looped_lora(peft_tmp, LoopedLoraConfig(num_loops=2, assoc_rank=8, assoc_alpha=16.0), is_trainable=True)
    with torch.no_grad():
        for cell_list in ctrl_tmp.moe_cells.values():
            for cell in cell_list:
                nn.init.normal_(cell.assoc_B.weight, 0.0, 0.04)
        for rc in ctrl_tmp.rank_cells.values():
            for st in rc.steps:
                nn.init.normal_(st[2].weight, 0.0, 0.04)
    peft_tmp.save_pretrained(lora_dir)
    assert save_looped_lora(peft_tmp, lora_dir)
    detach_looped_lora(peft_tmp)
    del peft_tmp

    engram_dir = tmp_path / "engram_base"
    sidecar = _build_sidecar_128(tok, cpu_offload=False, attn_scale=0.0)
    sidecar.save_pretrained(engram_dir, dtype=torch.bfloat16)

    collect_chat_completion(
        stream_chat_events(base_model, tok, TURNS_1, max_new_tokens=5, temperature=0.0, sidecar=sidecar)
    )
    assert not hasattr(backbone, "_edama_static_runner"), "detaching Engram sidecar at end of stream must clear _edama_static_runner"

    with sidecar.attach(base_model):
        prompt_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        fast_generate(base_model, base_model.generate, input_ids=prompt_ids, max_new_tokens=4, do_sample=False)
        assert hasattr(backbone, "_edama_static_runner")
    assert not hasattr(backbone, "_edama_static_runner"), "EngramAttachment.remove must clear _edama_static_runner"

    ctrl_direct = attach_looped_lora(base_model, LoopedLoraConfig(num_loops=2, assoc_rank=8), is_trainable=True)
    assert ctrl_direct is not None
    collect_chat_completion(stream_chat_events(base_model, tok, TURNS_1, max_new_tokens=5, temperature=0.0))
    assert hasattr(backbone, "_edama_static_runner")

    with sidecar.attach(base_model):
        sidecar.train()
        sample_ids = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.long)
        loss = base_model(input_ids=sample_ids, labels=sample_ids, use_cache=False).loss
        loss.backward()
        assert sidecar.layers["0"].output_scale.grad is not None, "training backward must retain gradients"
        sidecar.eval()
    base_model.zero_grad(set_to_none=True)

    detach_looped_lora(base_model)
    assert not hasattr(backbone, "_edama_static_runner"), "detach_looped_lora must clear _edama_static_runner"

    mgr = RuntimeManager(work_dir=tmp_path / "work_mgr")
    mgr.attach_preloaded_model(base_model, tok, model_id="tiny-fast-128")
    assert "generate" not in base_model.__dict__
    plain_out = collect_chat_completion(
        stream_chat_events(mgr.model, mgr.tokenizer, TURNS_1, max_new_tokens=6, temperature=0.0, prefix_cache=mgr.prefix_cache)
    )
    assert hasattr(backbone, "_edama_static_runner")
    assert mgr.prefix_cache.get_stats()["slots_used"] == 1

    mgr.switch_adapters(lora_path=str(lora_dir), engram_path=str(engram_dir), engram_cpu_offload=False)
    assert mgr.prefix_cache.get_stats()["slots_used"] == 0
    assert not hasattr(backbone, "_edama_static_runner")
    assert mgr.model is not None and "generate" not in mgr.model.__dict__

    adapted_out = collect_chat_completion(
        stream_chat_events(
            mgr.model,
            mgr.tokenizer,
            TURNS_1,
            max_new_tokens=6,
            temperature=0.0,
            sidecar=mgr.sidecar,
            prefix_cache=mgr.prefix_cache,
        )
    )
    assert adapted_out["content"] != plain_out["content"]

    fast_generate(mgr.model, mgr.model.generate, input_ids=torch.tensor([[10, 11, 12, 13]]), max_new_tokens=4, do_sample=False)
    assert hasattr(backbone, "_edama_static_runner")

    edit_res = mgr.run_live_engram_edit(
        lore_data={"edits": [{"system": "私", "prompt": "合言葉", "answer": "琥珀堂"}]},
        base_engram_dir=str(engram_dir),
        output_name="edited_fast",
        steps=2,
        lr=0.05,
        lambda_anchor=0.1,
    )
    assert Path(edit_res["output_dir"]).is_dir()
    assert mgr.prefix_cache.get_stats()["slots_used"] == 0
    assert not hasattr(backbone, "_edama_static_runner")

    mamba_before_edited = counts["mamba2_step"]
    edited_stream = collect_chat_completion(
        stream_chat_events(
            mgr.model,
            mgr.tokenizer,
            TURNS_1,
            max_new_tokens=6,
            temperature=0.0,
            sidecar=mgr.sidecar,
            prefix_cache=mgr.prefix_cache,
        )
    )
    assert edited_stream["stats"]["completion_tokens"] >= 1
    assert counts["mamba2_step"] > mamba_before_edited, "live EngramEdit sidecar must stay eligible for fast_decode"
    assert not hasattr(backbone, "_edama_static_runner")

    fast_generate(mgr.model, mgr.model.generate, input_ids=torch.tensor([[10, 11, 12, 13]]), max_new_tokens=4, do_sample=False)
    assert hasattr(backbone, "_edama_static_runner")
    mgr.switch_adapters(lora_path="", engram_path="")
    assert not hasattr(backbone, "_edama_static_runner")
    restored_out = collect_chat_completion(
        stream_chat_events(mgr.model, mgr.tokenizer, TURNS_1, max_new_tokens=6, temperature=0.0, prefix_cache=mgr.prefix_cache)
    )
    assert restored_out["content"] == plain_out["content"]
    assert hasattr(backbone, "_edama_static_runner")

    mgr.unload_model()
    assert not hasattr(backbone, "_edama_static_runner")
    assert "generate" not in base_model.__dict__
