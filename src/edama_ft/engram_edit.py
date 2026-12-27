from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from edama_ft.character_dataset import normalize_lore_data
from edama_ft.collator import render_prompt_for_inference
from edama_ft.engram import EdamaEngramSidecar, _unwrap_backbone
from edama_ft.looped_lora import load_lora_adapter
from edama_ft.schema import ChatTurn
from edama_ft.train_lora import _enable_grad_checkpointing, enforce_single_gpu0, load_base_model


def _build_edit_batch(
    entry: dict[str, Any],
    tokenizer,
    device: torch.device,
    pad_to_multiple_of: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    system = str(entry.get("system", "")).strip()
    user = str(entry["prompt"]).strip()
    answer = str(entry["answer"]).strip()
    turns = []
    if system:
        turns.append(ChatTurn(role="system", content=system))
    turns.append(ChatTurn(role="user", content=user))
    prefix_text = render_prompt_for_inference(turns, tokenizer, enable_thinking=False)
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    if not answer_ids:
        raise ValueError(f"Empty tokenized answer for entry: {entry}")
    raw_ids = prefix_ids + answer_ids
    raw_labels = ([-100] * len(prefix_ids)) + answer_ids
    if pad_to_multiple_of > 1 and len(raw_ids) % pad_to_multiple_of != 0:
        pad_len = pad_to_multiple_of - (len(raw_ids) % pad_to_multiple_of)
        tok_pad = getattr(tokenizer, "pad_token_id", None)
        pad_id = int(tok_pad) if tok_pad is not None else 1
        raw_ids.extend([pad_id] * pad_len)
        raw_labels.extend([-100] * pad_len)
    input_ids = torch.tensor([raw_ids], dtype=torch.long, device=device)
    labels = torch.tensor([raw_labels], dtype=torch.long, device=device)
    return input_ids, labels


@torch.no_grad()
def _score_pairs(
    model: torch.nn.Module,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float]:
    losses = []
    for input_ids, labels in pairs:
        out = model(input_ids=input_ids, labels=labels, use_cache=False)
        losses.append(float(out.loss.detach().float().item()))
    mean_nll = sum(losses) / max(1, len(losses))
    return mean_nll, math.exp(-mean_nll)


def _template_frame_ids(tokenizer, device: torch.device) -> torch.Tensor:
    frame = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = tokenizer.encode(frame, add_special_tokens=False)
    return torch.tensor([ids], dtype=torch.long, device=device)


def _resolve_cli_hyperparams(
    has_lora: bool,
    steps: int | None,
    lr: float | None,
    lambda_anchor: float | None,
) -> tuple[int, float, float]:
    """Return safe post-LoRA defaults when --lora is attached, or standalone defaults otherwise."""
    if has_lora:
        return (
            30 if steps is None else steps,
            0.02 if lr is None else lr,
            2.0 if lambda_anchor is None else lambda_anchor,
        )
    return (
        60 if steps is None else steps,
        0.05 if lr is None else lr,
        5.0 if lambda_anchor is None else lambda_anchor,
    )


def _snapshot_sidecar_non_embedding(
    sidecar: EdamaEngramSidecar,
) -> list[tuple[torch.nn.Parameter, torch.device, torch.dtype, torch.Tensor]]:
    snap: list[tuple[torch.nn.Parameter, torch.device, torch.dtype, torch.Tensor]] = []
    for layer in sidecar.layers.values():
        skip_ids = {
            id(layer.multi_head_embedding.embedding.weight),
            id(layer.uni_embed.weight),
        }
        for p in layer.parameters():
            if id(p) in skip_ids:
                continue
            snap.append((p, p.device, p.dtype, p.detach().cpu().clone()))
    return snap


def _restore_sidecar_non_embedding(
    snap: list[tuple[torch.nn.Parameter, torch.device, torch.dtype, torch.Tensor]],
) -> None:
    with torch.no_grad():
        for p, orig_dev, orig_dtype, cpu_val in snap:
            p.data = cpu_val.to(device=orig_dev, dtype=orig_dtype)


def edit_engram_lore(
    model: torch.nn.Module,
    sidecar: EdamaEngramSidecar,
    tokenizer,
    lore_data: dict[str, Any],
    steps: int = 80,
    lr: float = 0.05,
    lambda_anchor: float = 5.0,
    init_zero_scale: bool = True,
    tune_projections: bool = True,
    eval_every: int = 10,
    rollback_on_degrade: bool = True,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Frequency-regularized n-gram embedding edit (EngramEdit-style) with frozen backbone."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    if dev.type == "cuda":
        enforce_single_gpu0()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in sidecar.parameters():
        p.requires_grad_(False)

    model.eval()
    sidecar.eval()
    sidecar.__dict__.pop("_edama_sidecar_runner", None)

    normalized_lore, _ = normalize_lore_data(lore_data)
    edit_pairs = [_build_edit_batch(e, tokenizer, dev) for e in normalized_lore["edits"]]
    probe_pairs = [_build_edit_batch(e, tokenizer, dev) for e in normalized_lore["eval_paraphrases"]]
    unrelated_pairs = [_build_edit_batch(e, tokenizer, dev) for e in normalized_lore["unrelated_controls"]]

    detached_probe_nll, detached_probe_prob = _score_pairs(model, probe_pairs)
    detached_unrel_nll = _score_pairs(model, unrelated_pairs)[0] if unrelated_pairs else 0.0

    with sidecar.attach(model):
        before_edit_nll, before_edit_prob = _score_pairs(model, probe_pairs)
        before_unrel_nll = _score_pairs(model, unrelated_pairs)[0] if unrelated_pairs else 0.0

    # Snapshot step-0 non-embedding state before init_zero_scale or FP32 casts mutate it.
    best_step = 0
    best_probe_nll = before_edit_nll
    best_param_state = _snapshot_sidecar_non_embedding(sidecar) if rollback_on_degrade else None
    best_ngram_deltas: dict[str, torch.Tensor] | None = None
    best_uni_deltas: dict[str, torch.Tensor] | None = None
    rolled_back = False

    proj_and_scale_params: list[torch.nn.Parameter] = []
    orig_proj_weights: list[tuple[torch.nn.Parameter, torch.Tensor]] = []

    for layer in sidecar.layers.values():
        if init_zero_scale:
            if float(layer.output_scale.detach().abs().item()) < 0.05:
                layer.output_scale.data.fill_(0.10)
            if tune_projections and float(layer.attn_scale.detach().abs().item()) < 1e-4:
                layer.attn_scale.data.fill_(0.15)
        layer.multi_head_embedding.embedding.weight.requires_grad_(False)
        layer.uni_embed.weight.requires_grad_(False)

        if tune_projections:
            for mod in (
                layer.key_proj,
                layer.value_proj,
                layer.uni_proj,
                layer.key_norm,
                layer.query_norm,
                layer.short_conv,
            ):
                mod.to(device=dev, dtype=torch.float32)
            layer.output_scale.data = layer.output_scale.data.to(device=dev, dtype=torch.float32)
            layer.attn_scale.data = layer.attn_scale.data.to(device=dev, dtype=torch.float32)
            for scale_p in (layer.output_scale, layer.attn_scale):
                scale_p.requires_grad_(True)
                proj_and_scale_params.append(scale_p)
            for proj_p in (
                layer.key_proj.weight,
                layer.value_proj.weight,
                layer.uni_proj.weight,
                layer.short_conv.conv.weight,
            ):
                proj_p.requires_grad_(True)
                proj_and_scale_params.append(proj_p)
                orig_proj_weights.append((proj_p, proj_p.detach().clone()))

    slot_freq: dict[str, torch.Tensor] = {}
    touched_indices: dict[str, torch.Tensor] = {}
    uni_touched_indices: dict[str, torch.Tensor] = {}
    frame_ids = _template_frame_ids(tokenizer, dev)

    with torch.no_grad():
        for key, layer in sidecar.layers.items():
            w = layer.multi_head_embedding.embedding.weight
            offsets = layer.multi_head_embedding.offsets.to(dev)
            lookup = layer.hasher.lookup_table.to(dev)

            tpl_hashes, _ = layer.hasher(frame_ids)
            tpl_shifted = torch.unique((tpl_hashes.to(dev) + offsets).reshape(-1))
            tpl_comp = torch.unique(lookup[frame_ids.clamp(min=0, max=lookup.numel() - 1)].reshape(-1))

            counts = torch.zeros(w.shape[0], dtype=torch.float32, device=dev)
            for ids, _ in unrelated_pairs:
                hashes, _ = layer.hasher(ids)
                flat = (hashes.to(dev) + offsets).reshape(-1)
                counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
            slot_freq[key] = counts

            edit_slots = []
            edit_comp = []
            for ids, _labels in edit_pairs:
                hashes, _ = layer.hasher(ids)
                edit_slots.append((hashes.to(dev) + offsets).reshape(-1))
                edit_comp.append(lookup[ids.clamp(min=0, max=lookup.numel() - 1)].reshape(-1))
            if edit_slots:
                uniq = torch.unique(torch.cat(edit_slots), sorted=True)
                touched_indices[key] = uniq[~torch.isin(uniq, tpl_shifted)]
                uniq_u = torch.unique(torch.cat(edit_comp), sorted=True)
                uni_touched_indices[key] = uniq_u[~torch.isin(uniq_u, tpl_comp)]
            else:
                touched_indices[key] = torch.empty(0, dtype=torch.long, device=dev)
                uni_touched_indices[key] = torch.empty(0, dtype=torch.long, device=dev)

    # Optimize sparse GPU deltas (< 2.5 MB) instead of differentiating the full 268M-row embedding table.
    ngram_deltas: dict[str, nn.Parameter] = {}
    uni_deltas: dict[str, nn.Parameter] = {}
    delta_params: list[nn.Parameter] = []
    for key, layer in sidecar.layers.items():
        nd = nn.Parameter(
            torch.zeros(
                (touched_indices[key].numel(), layer.multi_head_embedding.embed_dim),
                dtype=torch.float32,
                device=dev,
            )
        )
        ud = nn.Parameter(
            torch.zeros(
                (uni_touched_indices[key].numel(), layer.uni_dim),
                dtype=torch.float32,
                device=dev,
            )
        )
        ngram_deltas[key] = nd
        uni_deltas[key] = ud
        if nd.numel() > 0:
            delta_params.append(nd)
        if ud.numel() > 0:
            delta_params.append(ud)

    param_groups: list[dict[str, Any]] = []
    if delta_params:
        param_groups.append({"params": delta_params, "lr": lr})
    if proj_and_scale_params:
        param_groups.append({"params": proj_and_scale_params, "lr": min(4e-3, lr * 0.08)})
    optimizer = torch.optim.Adam(param_groups) if param_groups else None

    backbone = _unwrap_backbone(model)
    saved_blk_training = [(blk, blk.__dict__.get("training", False)) for blk in backbone.layers]
    saved_blk_gc = [(blk, getattr(blk, "gradient_checkpointing", False)) for blk in backbone.layers]
    delta_handles: list[Any] = []

    def _make_ngram_hook(idx_t: torch.Tensor, offsets_t: torch.Tensor, delta_p: nn.Parameter):
        def _hook(_mod, args, base_out):
            if idx_t.numel() == 0:
                return base_out
            shifted = args[0].to(dev) + offsets_t
            pos = torch.searchsorted(idx_t, shifted).clamp(0, idx_t.numel() - 1)
            hit = (idx_t[pos] == shifted).unsqueeze(-1)
            dvals = torch.where(hit, delta_p[pos], torch.zeros(1, device=dev, dtype=torch.float32))
            return (base_out.to(device=dev, dtype=torch.float32) + dvals).to(dtype=base_out.dtype)

        return _hook

    def _make_uni_hook(uidx_t: torch.Tensor, udelta_p: nn.Parameter):
        def _hook(_mod, args, base_u):
            if uidx_t.numel() == 0:
                return base_u
            cid = args[0].to(dev)
            pos_u = torch.searchsorted(uidx_t, cid).clamp(0, uidx_t.numel() - 1)
            hit_u = (uidx_t[pos_u] == cid).unsqueeze(-1)
            dvals_u = torch.where(hit_u, udelta_p[pos_u], torch.zeros(1, device=dev, dtype=torch.float32))
            return (base_u.to(device=dev, dtype=torch.float32) + dvals_u).to(dtype=base_u.dtype)

        return _hook

    try:
        for key, layer in sidecar.layers.items():
            offsets_dev = layer.multi_head_embedding.offsets.to(dev)
            delta_handles.append(
                layer.multi_head_embedding.register_forward_hook(
                    _make_ngram_hook(touched_indices[key], offsets_dev, ngram_deltas[key])
                )
            )
            delta_handles.append(
                layer.uni_embed.register_forward_hook(
                    _make_uni_hook(uni_touched_indices[key], uni_deltas[key])
                )
            )

        # Enable block-level checkpointing without calling train(True), keeping all Dropout layers in eval mode.
        _enable_grad_checkpointing(model)
        model.eval()
        for blk in backbone.layers:
            blk.__dict__["training"] = True
            if hasattr(blk, "gradient_checkpointing"):
                blk.gradient_checkpointing = True

        with sidecar.attach(model):
            sidecar.eval()
            for step in range(1, steps + 1):
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                n_edits = max(1, len(edit_pairs))
                lm_loss_val = 0.0
                for input_ids, labels in edit_pairs:
                    out = model(input_ids=input_ids, labels=labels, use_cache=False)
                    pair_loss = out.loss.float() / float(n_edits)
                    pair_loss.backward()
                    lm_loss_val += float(pair_loss.detach().item())
                    del out, pair_loss

                anchor_loss = torch.zeros((), device=dev, dtype=torch.float32)
                for key in sidecar.layers:
                    idx = touched_indices[key]
                    if idx.numel() > 0:
                        penalty = (1.0 + slot_freq[key][idx]).unsqueeze(-1)
                        anchor_loss = anchor_loss + (penalty * ngram_deltas[key].pow(2)).sum(dim=-1).mean()
                    ud = uni_deltas[key]
                    if ud.numel() > 0:
                        anchor_loss = anchor_loss + 0.5 * ud.pow(2).sum(dim=-1).mean()
                for proj_p, p0 in orig_proj_weights:
                    anchor_loss = anchor_loss + 0.05 * (proj_p - p0).pow(2).mean()
                if anchor_loss.requires_grad:
                    (lambda_anchor * anchor_loss).backward()

                if optimizer is not None:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                eval_msg = ""
                if rollback_on_degrade and eval_every > 0 and (step % eval_every == 0 or step == steps):
                    blk_tr_now = [(blk, blk.__dict__.get("training", False)) for blk in backbone.layers]
                    for blk, _ in blk_tr_now:
                        blk.__dict__["training"] = False
                    try:
                        cur_probe_nll, _ = _score_pairs(model, probe_pairs)
                    finally:
                        for blk, was_tr in blk_tr_now:
                            blk.__dict__["training"] = was_tr
                    if cur_probe_nll < best_probe_nll:
                        best_probe_nll = cur_probe_nll
                        best_step = step
                        best_param_state = _snapshot_sidecar_non_embedding(sidecar)
                        best_ngram_deltas = {k: v.detach().cpu().clone() for k, v in ngram_deltas.items()}
                        best_uni_deltas = {k: v.detach().cpu().clone() for k, v in uni_deltas.items()}
                    eval_msg = f" probe_nll={cur_probe_nll:.4f} best={best_probe_nll:.4f}@{best_step}"
                if step == 1 or step % 10 == 0 or step == steps or eval_msg:
                    print(
                        f"[engram-edit {step:03d}/{steps:03d}] lm_loss={lm_loss_val:.4f} "
                        f"anchor={anchor_loss.item():.6f}{eval_msg}",
                        flush=True,
                    )

        if rollback_on_degrade and best_step < steps:
            if best_param_state is not None:
                _restore_sidecar_non_embedding(best_param_state)
            with torch.no_grad():
                for key in sidecar.layers:
                    if best_ngram_deltas is None:
                        ngram_deltas[key].data.zero_()
                    else:
                        ngram_deltas[key].data.copy_(best_ngram_deltas[key].to(device=dev, dtype=torch.float32))
                    if best_uni_deltas is None:
                        uni_deltas[key].data.zero_()
                    else:
                        uni_deltas[key].data.copy_(best_uni_deltas[key].to(device=dev, dtype=torch.float32))
            rolled_back = True
            print(
                f"[engram-edit] rolled back to step {best_step} (best_probe_nll={best_probe_nll:.4f})",
                flush=True,
            )

        with torch.no_grad():
            for key, layer in sidecar.layers.items():
                idx = touched_indices[key]
                if idx.numel() > 0:
                    w_param = layer.multi_head_embedding.embedding.weight
                    idx_w = idx.to(w_param.device)
                    w_param.data[idx_w] = w_param.data[idx_w] + ngram_deltas[key].detach().to(
                        device=w_param.device,
                        dtype=w_param.dtype,
                    )
                    ngram_deltas[key].data.zero_()
                uidx = uni_touched_indices[key]
                if uidx.numel() > 0:
                    u_param = layer.uni_embed.weight
                    uidx_u = uidx.to(u_param.device)
                    u_param.data[uidx_u] = u_param.data[uidx_u] + uni_deltas[key].detach().to(
                        device=u_param.device,
                        dtype=u_param.dtype,
                    )
                    uni_deltas[key].data.zero_()
    finally:
        for h in delta_handles:
            h.remove()
        for blk, was_tr in saved_blk_training:
            blk.__dict__["training"] = was_tr
        for blk, was_gc in saved_blk_gc:
            if hasattr(blk, "gradient_checkpointing"):
                blk.gradient_checkpointing = was_gc
        model.eval()
        sidecar.eval()
        sidecar.__dict__.pop("_edama_sidecar_runner", None)

    with sidecar.attach(model):
        after_edit_nll, after_edit_prob = _score_pairs(model, probe_pairs)
        after_unrel_nll = _score_pairs(model, unrelated_pairs)[0] if unrelated_pairs else 0.0

    scales = {
        key: {
            "output_scale": float(layer.output_scale.detach().item()),
            "attn_scale": float(layer.attn_scale.detach().item()),
            "uni_proj_norm": float(layer.uni_proj.weight.detach().float().norm().item()),
        }
        for key, layer in sidecar.layers.items()
    }
    report = {
        "num_edits": len(edit_pairs),
        "num_probes": len(probe_pairs),
        "num_unrelated": len(unrelated_pairs),
        "steps": steps,
        "lr": lr,
        "lambda_anchor": lambda_anchor,
        "eval_every": eval_every,
        "rollback_on_degrade": rollback_on_degrade,
        "best_step": best_step,
        "rolled_back": rolled_back,
        "tune_projections": tune_projections,
        "scales": scales,
        "detached_probe_nll": detached_probe_nll,
        "detached_probe_geo_prob": detached_probe_prob,
        "detached_unrelated_nll": detached_unrel_nll,
        "before_probe_nll": before_edit_nll,
        "after_probe_nll": after_edit_nll,
        "before_probe_geo_prob": before_edit_prob,
        "after_probe_geo_prob": after_edit_prob,
        "nll_delta": after_edit_nll - before_edit_nll,
        "nll_delta_vs_detached": after_edit_nll - detached_probe_nll,
        "before_unrelated_nll": before_unrel_nll,
        "after_unrelated_nll": after_unrel_nll,
        "unrelated_drift": after_unrel_nll - before_unrel_nll,
        "unrelated_drift_vs_detached": after_unrel_nll - detached_unrel_nll,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Inject character lore into external Engram embeddings.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--lora", type=Path, default=None, help="Optional LoRA (or Looped LoRA) adapter to attach before calibrating EngramEdit.")
    parser.add_argument("--engram-dir", type=Path, required=True)
    parser.add_argument("--lore-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=None, help="Defaults to 30 with --lora, else 60.")
    parser.add_argument("--lr", type=float, default=None, help="Defaults to 0.02 with --lora, else 0.05.")
    parser.add_argument("--lambda-anchor", type=float, default=None, help="Defaults to 2.0 with --lora, else 5.0.")
    parser.add_argument("--eval-every", type=int, default=10, help="Evaluate eval_paraphrases NLL every N steps.")
    parser.add_argument("--no-rollback", action="store_true", help="Disable rollback to best eval_paraphrases NLL.")
    parser.add_argument("--no-tune-projections", action="store_true")
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument("--vram-budget-gib", type=float, default=None)
    parser.add_argument("--headroom-gib", type=float, default=3.5)
    args = parser.parse_args()

    steps, lr, lambda_anchor = _resolve_cli_hyperparams(
        has_lora=args.lora is not None,
        steps=args.steps,
        lr=args.lr,
        lambda_anchor=args.lambda_anchor,
    )
    print(
        f"[engram-edit] config: has_lora={args.lora is not None} steps={steps} lr={lr} "
        f"lambda_anchor={lambda_anchor} eval_every={args.eval_every} rollback={not args.no_rollback}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    model = load_base_model(
        args.base_model,
        device_index=0,
        low_vram=args.low_vram,
        vram_budget_gib=args.vram_budget_gib,
        headroom_gib=args.headroom_gib,
    )
    if args.lora is not None:
        model = load_lora_adapter(model, args.lora, is_trainable=False)
        print(f"[engram-edit] attached adapter from {args.lora}", flush=True)
    sidecar = EdamaEngramSidecar.from_pretrained(args.engram_dir, cpu_offload=False)
    sidecar.move_to_device(torch.device("cuda:0"), dtype=torch.bfloat16)

    lore_data = json.loads(args.lore_json.read_text(encoding="utf-8"))
    report = edit_engram_lore(
        model=model,
        sidecar=sidecar,
        tokenizer=tokenizer,
        lore_data=lore_data,
        steps=steps,
        lr=lr,
        lambda_anchor=lambda_anchor,
        tune_projections=not args.no_tune_projections,
        eval_every=args.eval_every,
        rollback_on_degrade=not args.no_rollback,
        device="cuda:0",
    )
    sidecar.save_pretrained(args.output_dir, dtype=torch.bfloat16)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "edit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
