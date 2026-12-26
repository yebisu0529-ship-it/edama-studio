from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h.modeling_nemotron_h import (
    NemotronHMamba2Mixer,
    NemotronHRMSNorm,
    NemotronHRMSNormGated,
    NemotronHTopkRouter,
)

from edama_ft.compact_moe import Int4NemotronHExperts, load_compact_edama_model
from edama_ft.engram import EdamaEngramSidecar
from edama_ft.looped_lora import (
    LoopedLoraConfig,
    MoERecurrentStepCell,
    RankRecurrentCell,
    attach_looped_lora,
    detach_looped_lora,
)
from edama_ft.schema import EngramHyperConfig
from edama_studio.cpu_moe import install_hybrid_cpu_moe_patches, remove_hybrid_cpu_moe_patches
from edama_studio.cuda_moe import (
    cuda_gqa_decode_bf16,
    cuda_mamba2_step_bf16,
    cuda_moe_err_norm_mod_bf16,
    cuda_moe_int4_forward,
    cuda_moe_rec_epilogue_bf16,
    cuda_rank_recurrent_bf16,
    cuda_relu2_bf16,
    cuda_rmsnorm_bf16,
    cuda_rmsnorm_gated_bf16,
    cuda_topk_router,
    load_native_cuda_moe,
)
from edama_studio.fast_decode import SuffixNgramSpeculator


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def test_suffix_ngram_speculator_indexing_and_adaptive_throttle() -> None:
    spec = SuffixNgramSpeculator([10, 20, 30, 40, 50, 60, 20, 30])
    # 2-gram (20, 30) matches continuation [40, 50, 60, 20]
    draft2, order2 = spec.draft(max_k=4)
    assert order2 == 2
    assert draft2 == [40, 50, 60, 20]

    # 3-gram takes precedence over 2-gram when available
    spec.extend([40])
    draft3, order3 = spec.draft(max_k=3)
    assert order3 == 3
    assert draft3 == [50, 60, 20]

    # Adaptive EWMA throttle gates cold 2-gram fallback below 15% while preserving 3-gram hits
    for _ in range(5):
        spec.record_outcome(match_order=2, drafted_k=4, accepted_extra=0)
    spec.extend([88, 99, 20, 30])  # n=13 ((n & 3) != 0); only 2-gram (20, 30) matches
    throttled_draft, throttled_order = spec.draft(max_k=4)
    assert throttled_draft == [] and throttled_order == 0

    spec.extend([40])  # now 3-gram (20, 30, 40) matches the most recent occurrence -> [88, 99]!
    draft3_again, order3_again = spec.draft(max_k=2)
    assert order3_again == 3 and draft3_again == [88, 99]


def test_int4_binary_cache_roundtrip_and_invalidation(tmp_path: Path) -> None:
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        layers_block_type=["mamba", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        mamba_num_heads=4,
        mamba_head_dim=32,
        n_groups=2,
        ssm_state_size=16,
        expand=2,
        chunk_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        n_shared_experts=1,
        mlp_hidden_act="relu2",
        experts_implementation="eager",
    )
    torch.manual_seed(77)
    ref_model = NemotronHForCausalLM(cfg).to(dtype=torch.bfloat16)
    ckpt_dir = tmp_path / "tiny_bf16"
    ckpt_dir.mkdir(parents=True)
    cfg.save_pretrained(ckpt_dir)
    save_file({k: v.contiguous() for k, v in ref_model.state_dict().items()}, str(ckpt_dir / "model.safetensors"))

    m1 = load_compact_edama_model(str(ckpt_dir), low_vram=True, group_size=64, compute_device=torch.device("cpu"))
    cache_dir = ckpt_dir / ".edama_int4_g64_cache"
    assert (cache_dir / "manifest.json").is_file()
    assert (cache_dir / "weights.bin").is_file()
    assert m1._compact_moe_info.get("loaded_from_int4_cache") is False

    m2 = load_compact_edama_model(str(ckpt_dir), low_vram=True, group_size=64, compute_device=torch.device("cpu"))
    assert m2._compact_moe_info.get("loaded_from_int4_cache") is True
    ex1 = m1.model.layers[1].mixer.experts
    ex2 = m2.model.layers[1].mixer.experts
    assert torch.equal(ex1.up_packed, ex2.up_packed)
    assert torch.equal(ex1.up_scales, ex2.up_scales)
    assert torch.equal(ex1.down_packed, ex2.down_packed)
    assert torch.equal(ex1.down_scales, ex2.down_scales)

    # Touching the source safetensors shard invalidates the cache automatically
    os.utime(ckpt_dir / "model.safetensors", ns=(1_900_000_000_000_000_000, 1_900_000_000_000_000_000))
    m3 = load_compact_edama_model(str(ckpt_dir), low_vram=True, group_size=64, compute_device=torch.device("cpu"))
    assert m3._compact_moe_info.get("loaded_from_int4_cache") is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused v300 kernel parity test")
def test_cuda_v300_fused_kernels_and_chunked_moe_parity() -> None:
    kern = load_native_cuda_moe()
    assert kern is not None and kern.version >= 300
    dev = torch.device("cuda:0")
    torch.manual_seed(2026)

    # 1. Chunked INT4 MoE across T=300 (>256 internal chunk boundary)
    x_m = torch.randn(300, 128, dtype=torch.bfloat16, device=dev)
    idx_m = torch.randint(0, 8, (300, 4), dtype=torch.int32, device=dev)
    w_m = torch.softmax(torch.randn(300, 4, dtype=torch.float32, device=dev), dim=-1)
    up_p = torch.randint(0, 256, (8, 128, 2, 32), dtype=torch.uint8, device=dev)
    up_s = (torch.rand(8, 128, 2, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    dn_p = torch.randint(0, 256, (8, 128, 2, 32), dtype=torch.uint8, device=dev)
    dn_s = (torch.rand(8, 128, 2, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    out_full = cuda_moe_int4_forward(x_m.float(), idx_m, w_m, up_p, up_s, dn_p, dn_s, True, False, kern)
    out_a = cuda_moe_int4_forward(x_m[:120].float(), idx_m[:120], w_m[:120], up_p, up_s, dn_p, dn_s, True, False, kern)
    out_b = cuda_moe_int4_forward(x_m[120:].float(), idx_m[120:], w_m[120:], up_p, up_s, dn_p, dn_s, True, False, kern)
    assert _max_diff(out_full, torch.cat([out_a, out_b], dim=0)) < 1e-5

    # 2. RMSNorm & strided Gated RMSNorm
    rn = NemotronHRMSNorm(256, eps=1e-5).to(device=dev, dtype=torch.bfloat16)
    x = torch.randn(5, 256, dtype=torch.bfloat16, device=dev)
    assert _max_diff(rn(x), cuda_rmsnorm_bf16(x, rn.weight, 1e-5, kern)) <= 1.6e-2

    grn = NemotronHRMSNormGated(256, group_size=64, eps=1e-5).to(device=dev, dtype=torch.bfloat16)
    gate_parent = torch.randn(5, 640, dtype=torch.bfloat16, device=dev)
    gate_view = gate_parent[:, :256]
    assert _max_diff(grn(x, gate_view), cuda_rmsnorm_gated_bf16(x, gate_view, grn.weight, 64, 1e-5, kern)) <= 1.6e-2

    # 3. MoERecurrentStepCell & RankRecurrentCell
    cell = MoERecurrentStepCell(256, 32, 64.0, 0.5, 1e-5).to(device=dev, dtype=torch.bfloat16)
    cell.err_scale.data = torch.tensor(0.35, dtype=torch.float32, device=dev)
    cell.shared_gate.data = torch.tensor(0.25, dtype=torch.float32, device=dev)
    h_cur = torch.randn(1, 4, 256, dtype=torch.bfloat16, device=dev)
    h_0 = torch.randn(1, 4, 256, dtype=torch.bfloat16, device=dev)
    umod_ref = rn(h_cur) + cell.err_scale.to(torch.bfloat16) * cell.err_norm(h_cur - h_0)
    umod_got = cuda_moe_err_norm_mod_bf16(h_cur, h_0, rn.weight, cell.err_norm.weight, cell.err_scale, 1e-5, 1e-5, kern)
    assert _max_diff(umod_ref, umod_got) <= 3.2e-2
    sh_d = torch.randn_like(h_cur)
    as_d = torch.randn_like(h_cur)
    ep_ref = h_cur + torch.tanh(cell.shared_gate).to(torch.bfloat16) * sh_d + (as_d * cell.scaling)
    assert _max_diff(ep_ref, cuda_moe_rec_epilogue_bf16(h_cur, sh_d, as_d, cell.shared_gate, cell.scaling, kern)) <= 3.2e-2
    assert _max_diff(F.relu(h_cur).square(), cuda_relu2_bf16(h_cur, kern)) == 0.0

    rc = RankRecurrentCell(32, 2, 1e-5).to(device=dev, dtype=torch.bfloat16)
    for st in rc.steps:
        nn.init.normal_(st[2].weight, 0.0, 0.1)
    z = torch.randn(6, 32, dtype=torch.bfloat16, device=dev)
    ptrs = (
        rc.steps[0][0].weight.data_ptr(), rc.steps[0][2].weight.data_ptr(),
        rc.steps[1][0].weight.data_ptr(), rc.steps[1][2].weight.data_ptr(),
        0, 0, 0, 0,
    )
    assert _max_diff(rc(z), cuda_rank_recurrent_bf16(z, ptrs, 2, 1e-5, kern)) <= 3.2e-2

    # 4. TopkRouter, Mamba2 step & GQA Flash-Decode
    r_cfg = NemotronHConfig(
        hidden_size=256, n_routed_experts=128, num_experts_per_tok=6,
        n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5,
    )
    router = NemotronHTopkRouter(r_cfg).to(device=dev)
    nn.init.normal_(router.weight, 0.0, 0.05)
    xr = torch.randn(5, 256, dtype=torch.bfloat16, device=dev)
    _, ref_w, ref_i = router(xr)
    got_w, got_i = cuda_topk_router(xr, router.weight, router.e_score_correction_bias, 6, True, 2.5, kern)
    assert torch.equal(torch.sort(ref_i, dim=-1)[0], torch.sort(got_i.long(), dim=-1)[0])
    assert _max_diff(torch.sort(ref_w, dim=-1)[0], torch.sort(got_w, dim=-1)[0]) < 1e-4

    m_cfg = NemotronHConfig(
        hidden_size=256, mamba_num_heads=8, mamba_head_dim=64, n_groups=2,
        ssm_state_size=128, conv_kernel=4, use_conv_bias=True, mamba_hidden_act="silu",
        layers_block_type=["mamba"], num_hidden_layers=1,
    )
    mixer = NemotronHMamba2Mixer(m_cfg, layer_idx=0).to(device=dev, dtype=torch.bfloat16).eval()
    mixer.A_log.data = mixer.A_log.data.float()
    mixer.D.data = mixer.D.data.float()
    mixer.dt_bias.data = mixer.dt_bias.data.float()
    proj1 = torch.randn(1, 1, 8 * 64 * 2 + 2 * 2 * 128 + 8, dtype=torch.bfloat16, device=dev) * 0.2
    c_st = torch.zeros(1, 8 * 64 + 2 * 2 * 128, 4, dtype=torch.bfloat16, device=dev)
    r_st = torch.zeros(1, 8, 64, 128, dtype=torch.float32, device=dev)
    y_m = cuda_mamba2_step_bf16(
        proj1, c_st, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias,
        r_st, mixer.A_log, mixer.D, mixer.dt_bias, mixer.norm.weight,
        512, 1024, 8, 64, 2, 128, mixer.norm.variance_epsilon, kern,
    )
    assert y_m is not None and y_m.shape == (1, 1, 512) and torch.isfinite(y_m).all()

    k_cache = torch.randn((64, 2, 128), dtype=torch.bfloat16, device=dev)
    v_cache = torch.randn((64, 2, 128), dtype=torch.bfloat16, device=dev)
    cur_pos = torch.tensor([16], dtype=torch.int32, device=dev)
    q_n = torch.randn((1, 1, 8 * 128), dtype=torch.bfloat16, device=dev)
    k_n = torch.randn((1, 1, 2 * 128), dtype=torch.bfloat16, device=dev)
    v_n = torch.randn((1, 1, 2 * 128), dtype=torch.bfloat16, device=dev)
    y_a = cuda_gqa_decode_bf16(q_n, k_n, v_n, k_cache, v_cache, cur_pos, 8, 2, 128, 64, 128**-0.5, 1, kern)
    assert y_a is not None and y_a.shape == (1, 1, 1024) and int(cur_pos.item()) == 17


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for StaticCudaGraphRunner & hot-swap test")
def test_fast_decode_graph_spec_hotswap_and_autograd() -> None:
    dev = torch.device("cuda:0")
    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        layers_block_type=["mamba", "moe", "attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        mamba_num_heads=8,
        mamba_head_dim=64,
        n_groups=2,
        ssm_state_size=128,
        expand=2,
        chunk_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=256,
        n_shared_experts=1,
        mlp_hidden_act="relu2",
        experts_implementation="eager",
    )
    torch.manual_seed(2026)
    model = NemotronHForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
    q_ex = Int4NemotronHExperts(cfg, group_size=64, storage_device=dev, pin_memory=False)
    q_ex.up_packed.copy_(torch.randint(6, 11, q_ex.up_packed.shape, dtype=torch.uint8, device=dev))
    q_ex.up_scales.copy_(torch.rand(q_ex.up_scales.shape, dtype=torch.bfloat16, device=dev) * 0.02)
    q_ex.down_packed.copy_(torch.randint(6, 11, q_ex.down_packed.shape, dtype=torch.uint8, device=dev))
    q_ex.down_scales.copy_(torch.rand(q_ex.down_scales.shape, dtype=torch.bfloat16, device=dev) * 0.02)
    model.model.layers[1].mixer.experts = q_ex
    for mod in model.modules():
        if mod.__class__.__name__ == "NemotronHTopkRouter":
            mod.weight.data = mod.weight.data.float()
            mod.e_score_correction_bias.data = mod.e_score_correction_bias.data.float()
        elif hasattr(mod, "A_log"):
            mod.A_log.data = mod.A_log.data.float()
            mod.D.data = mod.D.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
    model.eval()
    install_hybrid_cpu_moe_patches(model)

    pat = torch.tensor([[11, 22, 33, 44, 55]], dtype=torch.long, device=dev)
    prompt = torch.cat([torch.randint(5, 200, (1, 24), device=dev), pat, torch.randint(5, 200, (1, 16), device=dev), pat], dim=1)

    old_fast = os.environ.get("EDAMA_FAST_DECODE")
    old_spec = os.environ.get("EDAMA_SPEC_DECODE")
    try:
        os.environ["EDAMA_FAST_DECODE"] = "1"
        os.environ["EDAMA_SPEC_DECODE"] = "0"
        out_g1 = model.generate(input_ids=prompt, max_new_tokens=16, do_sample=False, use_cache=True)

        os.environ["EDAMA_SPEC_DECODE"] = "1"
        out_spec = model.generate(input_ids=prompt, max_new_tokens=16, do_sample=False, use_cache=True)
        assert torch.equal(out_g1, out_spec), "Speculative T=5 verify must match T=1 CUDA Graph bit-for-bit"

        # Hot-attach Looped LoRA + Engram Sidecar -> verify automatic graph recapture & autograd preservation!
        l_cfg = LoopedLoraConfig(num_loops=2, assoc_rank=16)
        ctrl = attach_looped_lora(model, l_cfg, is_trainable=True).to(device=dev, dtype=torch.bfloat16)
        for cell in [c for ml in ctrl.moe_cells.values() for c in ml]:
            cell.err_scale.data = cell.err_scale.data.float()
            cell.shared_gate.data = cell.shared_gate.data.float()
            nn.init.normal_(cell.assoc_B.weight, 0.0, 0.05)

        e_cfg = EngramHyperConfig(
            vocab_size=256,
            hidden_size=256,
            layer_ids=[0],
            max_ngram_size=3,
            n_embed_per_ngram=64,
            n_head_per_ngram=4,
            pad_id=0,
        )
        sidecar = EdamaEngramSidecar(
            cfg=e_cfg,
            lookup_table=torch.arange(256, dtype=torch.long),
            compressed_pad_id=0,
            cpu_offload=False,
        ).move_to_device(dev, dtype=torch.bfloat16)
        sidecar.layers["0"].output_scale.data.fill_(0.25)
        sidecar.layers["0"].attn_scale.data.fill_(0.15)
        sidecar.eval()
        model.eval()

        with sidecar.attach(model):
            out_hot_g1 = model.generate(input_ids=prompt, max_new_tokens=12, do_sample=False, use_cache=True)
            assert out_hot_g1.shape == (1, prompt.shape[1] + 12)

            # Live training / Engram lore edit autograd check while hooks & patches remain installed!
            sidecar.train()
            loss = model(input_ids=prompt[:, :16], labels=prompt[:, :16], use_cache=False).loss
            loss.backward()
            assert sidecar.layers["0"].output_scale.grad is not None

        # Verify seamless compatibility with HybridPrefixCache (incoming pre-populated DynamicCache!)
        from edama_studio.kv_cache import HybridPrefixCache, KVCacheConfig, cache_kwarg_name

        sidecar.eval()
        sidecar.reset_state()
        pcache = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True))
        kw_name = cache_kwarg_name(model)
        with sidecar.attach(model):
            # Pre-populate prefix cache with the first 30 tokens of prompt, then verify T=1 Graph & T=5 Speculative match
            from transformers import DynamicCache

            sidecar.reset_state()
            live_c = DynamicCache(config=cfg)
            model(input_ids=prompt[:, :30], attention_mask=torch.ones_like(prompt[:, :30]), use_cache=True, logits_to_keep=1, **{kw_name: live_c})
            snap = pcache.snapshot_dynamic_cache(live_c, tuple(prompt[0, :30].tolist()), sidecar=sidecar)

            os.environ["EDAMA_SPEC_DECODE"] = "0"
            restored_t1 = pcache.restore_dynamic_cache(snap, cfg, dev)
            if snap.engram_snapshot is not None:
                sidecar.restore_session(snap.engram_snapshot, device=dev)
            got_prefixed_t1 = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
                **{kw_name: restored_t1},
            )

            os.environ["EDAMA_SPEC_DECODE"] = "1"
            restored_spec = pcache.restore_dynamic_cache(snap, cfg, dev)
            if snap.engram_snapshot is not None:
                sidecar.restore_session(snap.engram_snapshot, device=dev)
            got_prefixed_spec = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
                **{kw_name: restored_spec},
            )
            assert got_prefixed_spec.shape == (1, prompt.shape[1] + 10)
            assert torch.equal(got_prefixed_t1, got_prefixed_spec)

        detach_looped_lora(model)
        remove_hybrid_cpu_moe_patches(model)
    finally:
        if old_fast is None:
            os.environ.pop("EDAMA_FAST_DECODE", None)
        else:
            os.environ["EDAMA_FAST_DECODE"] = old_fast
        if old_spec is None:
            os.environ.pop("EDAMA_SPEC_DECODE", None)
        else:
            os.environ["EDAMA_SPEC_DECODE"] = old_spec
