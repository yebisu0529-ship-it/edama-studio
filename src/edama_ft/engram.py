from __future__ import annotations

import json
import math
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Regex, normalizers
from transformers import AutoTokenizer

from edama_ft.schema import EngramHyperConfig

_SESSION_ATTN_WINDOW = 2048  # positions that the attention can see during generation


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen: set[int]) -> int:
    candidate = start + 1
    while True:
        if _is_prime(candidate) and candidate not in seen:
            return candidate
        candidate += 1


def build_japanese_normalizer() -> normalizers.Sequence:
    # Omit NFD + StripAccents because they strip Japanese dakuten/handakuten (U+3099/U+309A).
    sentinel = "\ue000"
    return normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )


class JapaneseCompressedTokenizer:
    def __init__(self, tokenizer_or_path: Any, vocab_size: int | None = None) -> None:
        if isinstance(tokenizer_or_path, (str, Path)):
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_or_path))
        else:
            self.tokenizer = tokenizer_or_path
        self.normalizer = build_japanese_normalizer()
        total_vocab = max(len(self.tokenizer), vocab_size or 0)
        self.lookup_table, self.num_compressed = self._build_lookup(total_vocab)

    def _build_lookup(self, total_vocab: int) -> tuple[torch.Tensor, int]:
        key2new: dict[str, int] = {}
        lookup = torch.empty(total_vocab, dtype=torch.long)
        next_id = 0
        tok_len = len(self.tokenizer)
        for tid in range(total_vocab):
            if tid < tok_len:
                text = self.tokenizer.decode([tid], skip_special_tokens=False)
                if "\ufffd" in text:
                    key = self.tokenizer.convert_ids_to_tokens(tid) or f"<id:{tid}>"
                else:
                    norm = self.normalizer.normalize_str(text)
                    key = norm if norm else text
            else:
                key = f"<extra:{tid}>"
            nid = key2new.get(key)
            if nid is None:
                nid = next_id
                key2new[key] = nid
                next_id += 1
            lookup[tid] = nid
        return lookup, next_id

    def compress(self, input_ids: torch.Tensor) -> torch.Tensor:
        table = self.lookup_table.to(device=input_ids.device)
        clamped = input_ids.clamp(min=0, max=table.numel() - 1)
        return table[clamped]


def compute_layer_ngram_spec(cfg: EngramHyperConfig) -> tuple[dict[int, list[list[int]]], dict[int, torch.Tensor]]:
    seen_primes: set[int] = set()
    vocab_sizes: dict[int, list[list[int]]] = {}
    multipliers: dict[int, torch.Tensor] = {}
    max_long = np.iinfo(np.int64).max
    half_bound = max(1, (max_long // max(1, cfg.vocab_size)) // 2)
    prime_stride = 10007

    for layer_id in cfg.layer_ids:
        rng = np.random.default_rng(int(cfg.seed + prime_stride * int(layer_id)))
        r = rng.integers(low=0, high=half_bound, size=(cfg.max_ngram_size,), dtype=np.int64)
        multipliers[layer_id] = torch.from_numpy((r * 2 + 1).astype(np.int64))

        per_ngram: list[list[int]] = []
        for ngram in range(2, cfg.max_ngram_size + 1):
            base = cfg.engram_vocab_size[ngram - 2]
            head_sizes: list[int] = []
            start = base - 1
            for _ in range(cfg.n_head_per_ngram):
                p = _find_next_prime(start, seen_primes)
                seen_primes.add(p)
                head_sizes.append(p)
                start = p
            per_ngram.append(head_sizes)
        vocab_sizes[layer_id] = per_ngram
    return vocab_sizes, multipliers


class VectorizedNgramHasher(nn.Module):
    def __init__(
        self,
        max_ngram_size: int,
        head_vocab_sizes: list[list[int]],
        multipliers: torch.Tensor,
        lookup_table: torch.Tensor,
        compressed_pad_id: int,
    ) -> None:
        super().__init__()
        self.max_ngram_size = max_ngram_size
        self.head_vocab_sizes = head_vocab_sizes
        self.compressed_pad_id = compressed_pad_id
        self.register_buffer("multipliers", multipliers.clone(), persistent=True)
        self.register_buffer("lookup_table", lookup_table.clone(), persistent=True)
        flat_mods = [m for grp in head_vocab_sizes for m in grp]
        self.register_buffer("head_mods", torch.tensor(flat_mods, dtype=torch.long), persistent=True)
        self.ngram_head_counts = [len(grp) for grp in head_vocab_sizes]

    def forward(self, raw_ids: torch.Tensor, prev_compressed: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = raw_ids.shape
        clamped = raw_ids.clamp(min=0, max=self.lookup_table.numel() - 1)
        compressed = self.lookup_table[clamped.to(self.lookup_table.device)].to(raw_ids.device)
        pad_k = self.max_ngram_size - 1
        if prev_compressed is not None and prev_compressed.shape[0] == bsz:
            window = torch.cat([prev_compressed.to(compressed.device), compressed], dim=1)
        else:
            pad = torch.full((bsz, pad_k), self.compressed_pad_id, dtype=torch.long, device=compressed.device)
            window = torch.cat([pad, compressed], dim=1)

        shifts = [window[:, pad_k - k : pad_k - k + seq_len] for k in range(self.max_ngram_size)]
        all_hashes: list[torch.Tensor] = []
        mod_offset = 0
        for idx, n in enumerate(range(2, self.max_ngram_size + 1)):
            mix = shifts[0] * self.multipliers[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, shifts[k] * self.multipliers[k])
            mix = torch.bitwise_and(mix, 0x7FFFFFFFFFFFFFFF)
            n_heads = self.ngram_head_counts[idx]
            for j in range(n_heads):
                mod = self.head_mods[mod_offset + j]
                all_hashes.append(torch.remainder(mix, mod))
            mod_offset += n_heads

        hashes = torch.stack(all_hashes, dim=-1)
        new_prev = window[:, -pad_k:].detach()
        return hashes, new_prev


class MultiHeadEmbedding(nn.Module):
    def __init__(self, list_of_n: list[int], embed_dim: int, cpu_offload: bool = False) -> None:
        super().__init__()
        self.num_heads = len(list_of_n)
        self.embed_dim = embed_dim
        self.cpu_offload = cpu_offload
        offsets: list[int] = [0]
        for n in list_of_n[:-1]:
            offsets.append(offsets[-1] + n)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=True)
        self.embedding = nn.Embedding(num_embeddings=sum(list_of_n), embedding_dim=embed_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        if self.cpu_offload:
            shifted = hash_ids.to("cpu", non_blocking=False) + self.offsets.to("cpu")
            out = self.embedding(shifted)
            return out.to(device=hash_ids.device, non_blocking=True)
        shifted = hash_ids + self.offsets.to(hash_ids.device)
        return self.embedding(shifted)


class CausalShortConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 4, dilation: int = 3, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.pad_len = (kernel_size - 1) * dilation
        self.norm = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            bias=False,
            padding=0,
            dilation=dilation,
        )
        self.act = nn.SiLU()

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_bct = self.norm(x).transpose(1, 2)
        bsz, channels, _ = x_bct.shape
        if conv_state is not None and conv_state.shape[0] == bsz:
            padded = torch.cat([conv_state.to(device=x_bct.device, dtype=x_bct.dtype), x_bct], dim=-1)
        else:
            zeros = torch.zeros((bsz, channels, self.pad_len), dtype=x_bct.dtype, device=x_bct.device)
            padded = torch.cat([zeros, x_bct], dim=-1)
        y = self.act(self.conv(padded))
        new_state = padded[:, :, -self.pad_len :].detach() if self.pad_len > 0 else padded[:, :, :0].detach()
        return y.transpose(1, 2).contiguous(), new_state


@dataclass
class EngramSessionState:
    prev_compressed: dict[int, torch.Tensor]
    conv_states: dict[int, torch.Tensor]
    mem_keys: dict[int, torch.Tensor]
    mem_values: dict[int, torch.Tensor]

    @classmethod
    def empty(cls) -> EngramSessionState:
        return cls(prev_compressed={}, conv_states={}, mem_keys={}, mem_values={})

    def clear(self) -> None:
        self.prev_compressed.clear()
        self.conv_states.clear()
        self.mem_keys.clear()
        self.mem_values.clear()


class EdamaEngramLayer(nn.Module):
    def __init__(
        self,
        cfg: EngramHyperConfig,
        layer_id: int,
        head_vocab_sizes: list[list[int]],
        multipliers: torch.Tensor,
        lookup_table: torch.Tensor,
        compressed_pad_id: int,
        cpu_offload: bool = False,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = cfg.hidden_size
        self.hasher = VectorizedNgramHasher(
            max_ngram_size=cfg.max_ngram_size,
            head_vocab_sizes=head_vocab_sizes,
            multipliers=multipliers,
            lookup_table=lookup_table,
            compressed_pad_id=compressed_pad_id,
        )
        flat_n = [n for grp in head_vocab_sizes for n in grp]
        embed_dim = cfg.n_embed_per_ngram // cfg.n_head_per_ngram
        self.multi_head_embedding = MultiHeadEmbedding(flat_n, embed_dim, cpu_offload=cpu_offload)
        engram_dim = (cfg.max_ngram_size - 1) * cfg.n_embed_per_ngram
        self.key_proj = nn.Linear(engram_dim, cfg.hidden_size, bias=False)
        self.value_proj = nn.Linear(engram_dim, cfg.hidden_size, bias=False)
        self.key_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.query_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.short_conv = CausalShortConv(
            hidden_size=cfg.hidden_size,
            kernel_size=cfg.kernel_size,
            dilation=cfg.max_ngram_size,
            norm_eps=cfg.norm_eps,
        )
        self.output_scale = nn.Parameter(torch.zeros(1))
        self.attn_scale = nn.Parameter(torch.zeros(1))
        self.num_attn_heads = math.gcd(cfg.hidden_size, 16) or 1
        num_compressed = int(lookup_table.max().item()) + 1
        self.uni_dim = 64
        self.uni_embed = nn.Embedding(num_compressed, self.uni_dim)
        nn.init.normal_(self.uni_embed.weight, mean=0.0, std=0.02)
        self.uni_proj = nn.Linear(self.uni_dim, engram_dim, bias=False)
        nn.init.zeros_(self.uni_proj.weight)

    def _ensure_device(self, device: torch.device) -> None:
        # The hasher stays with the embedding tables, so an offloaded layer downloads the token ids and nothing else.
        table_device = torch.device("cpu") if self.multi_head_embedding.cpu_offload else device
        if self.key_proj.weight.device == device and self.hasher.lookup_table.device == table_device:
            return
        self.hasher.to(table_device)
        self.key_proj.to(device=device)
        self.value_proj.to(device=device)
        self.key_norm.to(device=device)
        self.query_norm.to(device=device)
        self.short_conv.to(device=device)
        self.uni_proj.to(device=device)
        self.output_scale.data = self.output_scale.data.to(device=device, dtype=torch.float32)
        self.attn_scale.data = self.attn_scale.data.to(device=device, dtype=torch.float32)
        if not self.multi_head_embedding.cpu_offload:
            self.multi_head_embedding.to(device=device)
            self.uni_embed.to(device=device)

    def compute_embeddings(
        self,
        raw_ids: torch.Tensor,
        prev_compressed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_ids = raw_ids.to(self.hasher.lookup_table.device)
        hashes, new_prev = self.hasher(raw_ids, prev_compressed=prev_compressed)
        embeds = self.multi_head_embedding(hashes).flatten(start_dim=-2)
        clamped = raw_ids.clamp(min=0, max=self.hasher.lookup_table.numel() - 1)
        comp_ids = self.hasher.lookup_table[clamped.to(self.hasher.lookup_table.device)].to(self.uni_embed.weight.device)
        uni_raw = self.uni_embed(comp_ids).to(
            device=self.uni_proj.weight.device,
            dtype=self.uni_proj.weight.dtype,
        )
        embeds = embeds.to(device=self.uni_proj.weight.device, dtype=uni_raw.dtype) + self.uni_proj(uni_raw)
        return embeds, hashes, new_prev

    def forward(
        self,
        hidden_states: torch.Tensor,
        raw_ids: torch.Tensor,
        session: EngramSessionState | None = None,
        use_session: bool = False,
    ) -> torch.Tensor:
        self._ensure_device(hidden_states.device)
        use_prev = use_session and session is not None and (self.layer_id in session.prev_compressed)
        prev_tok = session.prev_compressed.get(self.layer_id) if use_prev else None
        prev_conv = session.conv_states.get(self.layer_id) if use_prev else None

        embeds, _, new_prev = self.compute_embeddings(raw_ids, prev_compressed=prev_tok)
        target_dtype = self.key_proj.weight.dtype
        embeds_cast = embeds.to(dtype=target_dtype)
        h_cast = hidden_states.to(dtype=target_dtype)

        normed_key = self.key_norm(self.key_proj(embeds_cast))
        normed_query = self.query_norm(h_cast)
        dot = (normed_key * normed_query).sum(dim=-1, dtype=torch.float32) / math.sqrt(self.hidden_size)
        gate = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid().unsqueeze(-1).to(dtype=target_dtype)

        raw_val = self.value_proj(embeds_cast)
        gated_value = gate * raw_val
        conv_out, new_conv = self.short_conv(gated_value, conv_state=prev_conv)

        if use_session and session is not None:
            session.prev_compressed[self.layer_id] = new_prev
            session.conv_states[self.layer_id] = new_conv

        delta = (gated_value + conv_out) * self.output_scale.to(dtype=target_dtype)

        if use_prev and session is not None:
            attn_active = self.layer_id in session.mem_keys  # decided when the session started
        else:
            # Published adapters have a scale of 0, so the attention and its memory only cost time outside training.
            trainable = torch.is_grad_enabled() and self.attn_scale.requires_grad
            attn_active = trainable or bool(self.attn_scale.detach().abs().item() > 0.0)
        if attn_active:
            bsz, seq_len, _ = normed_query.shape
            attn_mask: torch.Tensor | None = None
            k_all, v_all = normed_key, raw_val
            if use_prev and session is not None:
                k_all = torch.cat([session.mem_keys[self.layer_id].to(device=k_all.device, dtype=target_dtype), k_all], dim=1)
                v_all = torch.cat([session.mem_values[self.layer_id].to(device=v_all.device, dtype=target_dtype), v_all], dim=1)
            if use_session and session is not None:
                # Each position sees itself and the ones before it in the window, however the prompt was split into passes.
                window = _SESSION_ATTN_WINDOW
                k_all, v_all = k_all[:, 1 - seq_len - window :], v_all[:, 1 - seq_len - window :]
                session.mem_keys[self.layer_id] = k_all[:, -window:].detach()
                session.mem_values[self.layer_id] = v_all[:, -window:].detach()
                past = k_all.shape[1] - seq_len
                if seq_len > 1 and past + seq_len > min(seq_len, window):
                    attn_mask = torch.ones((seq_len, past + seq_len), dtype=torch.bool, device=k_all.device)
                    attn_mask = attn_mask.tril(past).triu(past - window + 1)

            head_dim = self.hidden_size // self.num_attn_heads
            q_h = normed_query.view(bsz, seq_len, self.num_attn_heads, head_dim).transpose(1, 2)
            k_h = k_all.view(bsz, k_all.shape[1], self.num_attn_heads, head_dim).transpose(1, 2)
            v_h = v_all.view(bsz, v_all.shape[1], self.num_attn_heads, head_dim).transpose(1, 2)
            is_causal = seq_len > 1 and attn_mask is None
            attn_out = (
                F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=attn_mask, is_causal=is_causal)
                .transpose(1, 2)
                .reshape(bsz, seq_len, self.hidden_size)
            )
            delta = delta + attn_out * self.attn_scale.to(dtype=target_dtype)

        return delta.to(dtype=hidden_states.dtype)


class EdamaEngramSidecar(nn.Module):
    def __init__(
        self,
        cfg: EngramHyperConfig,
        lookup_table: torch.Tensor,
        compressed_pad_id: int,
        cpu_offload: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.cpu_offload = cpu_offload
        vocab_sizes, multipliers = compute_layer_ngram_spec(cfg)
        self.layers = nn.ModuleDict(
            {
                str(layer_id): EdamaEngramLayer(
                    cfg=cfg,
                    layer_id=layer_id,
                    head_vocab_sizes=vocab_sizes[layer_id],
                    multipliers=multipliers[layer_id],
                    lookup_table=lookup_table,
                    compressed_pad_id=compressed_pad_id,
                    cpu_offload=cpu_offload,
                )
                for layer_id in cfg.layer_ids
            }
        )
        self._session = EngramSessionState.empty()
        self._current_ids: torch.Tensor | None = None

    @classmethod
    def from_tokenizer(
        cls,
        cfg: EngramHyperConfig,
        tokenizer: Any | None = None,
        cpu_offload: bool = False,
    ) -> EdamaEngramSidecar:
        comp = JapaneseCompressedTokenizer(
            tokenizer if tokenizer is not None else cfg.tokenizer_name_or_path,
            vocab_size=cfg.vocab_size,
        )
        pad_idx = min(max(cfg.pad_id, 0), comp.lookup_table.numel() - 1)
        compressed_pad_id = int(comp.lookup_table[pad_idx].item())
        return cls(
            cfg=cfg,
            lookup_table=comp.lookup_table,
            compressed_pad_id=compressed_pad_id,
            cpu_offload=cpu_offload,
        )

    def move_to_device(self, device: torch.device | str, dtype: torch.dtype = torch.bfloat16) -> EdamaEngramSidecar:
        for layer in self.layers.values():
            layer.hasher.to("cpu" if self.cpu_offload else device)
            layer.key_proj.to(device=device, dtype=dtype)
            layer.value_proj.to(device=device, dtype=dtype)
            layer.key_norm.to(device=device, dtype=dtype)
            layer.query_norm.to(device=device, dtype=dtype)
            layer.short_conv.to(device=device, dtype=dtype)
            layer.uni_proj.to(device=device, dtype=dtype)
            layer.output_scale.data = layer.output_scale.data.to(device=device, dtype=torch.float32)
            layer.attn_scale.data = layer.attn_scale.data.to(device=device, dtype=torch.float32)
            if self.cpu_offload:
                layer.multi_head_embedding.to(device="cpu", dtype=dtype)
                layer.uni_embed.to(device="cpu", dtype=dtype)
            else:
                layer.multi_head_embedding.to(device=device, dtype=dtype)
                layer.uni_embed.to(device=device, dtype=dtype)
        return self

    def reset_state(self) -> None:
        self._session.clear()
        self._current_ids = None

    def train(self, mode: bool = True) -> EdamaEngramSidecar:
        if mode:
            self.__dict__.pop("_edama_sidecar_runner", None)
        return super().train(mode)

    def clone_session(self, device: torch.device | str | None = None) -> EngramSessionState:
        def _clone_map(src: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
            if device is None:
                return {int(k): v.detach().clone() for k, v in src.items()}
            target = torch.device(device)
            return {int(k): v.detach().to(device=target, copy=True) for k, v in src.items()}

        return EngramSessionState(
            prev_compressed=_clone_map(self._session.prev_compressed),
            conv_states=_clone_map(self._session.conv_states),
            mem_keys=_clone_map(self._session.mem_keys),
            mem_values=_clone_map(self._session.mem_values),
        )

    def restore_session(self, state: EngramSessionState, device: torch.device | str | None = None) -> None:
        def _restore_map(src: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
            if device is None:
                return {int(k): v.detach().clone() for k, v in src.items()}
            target = torch.device(device)
            return {int(k): v.detach().to(device=target, copy=True) for k, v in src.items()}

        self._session = EngramSessionState(
            prev_compressed=_restore_map(state.prev_compressed),
            conv_states=_restore_map(state.conv_states),
            mem_keys=_restore_map(state.mem_keys),
            mem_values=_restore_map(state.mem_values),
        )

    def set_current_input_ids(self, input_ids: torch.Tensor) -> None:
        self._current_ids = input_ids

    def attach(self, model: nn.Module) -> EngramAttachment:
        return EngramAttachment(model, self)

    def save_pretrained(self, output_dir: Path | str, dtype: torch.dtype = torch.bfloat16) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "engram_config.json").write_text(
            json.dumps(self.cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        sd: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu()
            if t.is_floating_point() and not (k.endswith("output_scale") or k.endswith("attn_scale")):
                t = t.to(dtype=dtype)
            sd[k] = t.contiguous()
        save_file(sd, str(out / "engram.safetensors"))

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: Path | str,
        cpu_offload: bool = False,
        tokenizer: Any | None = None,
    ) -> EdamaEngramSidecar:
        ckpt = Path(checkpoint_dir)
        cfg = EngramHyperConfig.from_dict(json.loads((ckpt / "engram_config.json").read_text(encoding="utf-8")))
        sd = load_file(str(ckpt / "engram.safetensors"))
        first_key = str(cfg.layer_ids[0])
        lookup = sd[f"layers.{first_key}.hasher.lookup_table"]
        pad_idx = min(max(cfg.pad_id, 0), lookup.numel() - 1)
        compressed_pad_id = int(lookup[pad_idx].item())
        # Built without values, because filling the tables with random numbers takes longer than reading the file.
        with torch.device("meta"):
            sidecar = cls(cfg=cfg, lookup_table=lookup, compressed_pad_id=compressed_pad_id, cpu_offload=cpu_offload)
        sidecar.to_empty(device="cpu")
        shapes = {k: v.shape for k, v in sidecar.state_dict().items()}
        for lid in cfg.layer_ids:
            for suffix in ("attn_scale", "uni_embed.weight", "uni_proj.weight"):
                full_k = f"layers.{lid}.{suffix}"
                if full_k not in sd:
                    sd[full_k] = torch.zeros(shapes[full_k])
                    if suffix == "uni_embed.weight":
                        nn.init.normal_(sd[full_k], std=0.02)
        sidecar.load_state_dict(sd, strict=True)
        return sidecar


def _unwrap_backbone(model: nn.Module) -> nn.Module:
    cur = model
    for _ in range(5):
        if hasattr(cur, "embeddings") and hasattr(cur, "layers"):
            return cur
        if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            nxt = cur.get_base_model()
            if nxt is not cur:
                cur = nxt
                continue
        if hasattr(cur, "model") and isinstance(cur.model, nn.Module):
            cur = cur.model
            continue
        break
    raise ValueError(f"Could not locate embeddings/layers on {type(model).__name__}")


def get_attached_engram_sidecar(model: nn.Module) -> EdamaEngramSidecar | None:
    try:
        backbone = _unwrap_backbone(model)
    except ValueError:
        return None
    ref = backbone.__dict__.get("_edama_active_sidecar_ref")
    sidecar = ref() if callable(ref) else None
    return sidecar if isinstance(sidecar, EdamaEngramSidecar) else None


def has_active_engram_attention(sidecar: EdamaEngramSidecar) -> bool:
    if sidecar._session.mem_keys:
        return True
    grad_on = torch.is_grad_enabled() and sidecar.training
    for layer in sidecar.layers.values():
        if grad_on and layer.attn_scale.requires_grad:
            return True
        if float(layer.attn_scale.detach().abs().item()) > 0.0:
            return True
    return False


class EngramAttachment:
    """Non-invasive forward hooks attaching EdamaEngramSidecar onto NemotronHForCausalLM."""

    def __init__(self, model: nn.Module, sidecar: EdamaEngramSidecar) -> None:
        self.model = model
        self.sidecar = sidecar
        self._handles: list[Any] = []
        self._backbone = _unwrap_backbone(model)
        if getattr(self._backbone, "_edama_engram_attached", False):
            raise RuntimeError("EdamaEngramSidecar is already attached to this backbone.")
        self._backbone._edama_engram_attached = True
        # Store a weakref in __dict__ so nn.Module.__setattr__ never registers the sidecar in state_dict or parameters.
        self._backbone.__dict__["_edama_active_sidecar_ref"] = weakref.ref(sidecar)
        self._backbone.__dict__.pop("_edama_static_runner", None)
        backbone = self._backbone

        def embed_hook(_mod, args, _output):
            if args and isinstance(args[0], torch.Tensor):
                self.sidecar.set_current_input_ids(args[0])

        self._handles.append(backbone.embeddings.register_forward_hook(embed_hook))

        for layer_id in sidecar.cfg.layer_ids:
            engram_layer = sidecar.layers[str(layer_id)]

            def make_pre_hook(el: EdamaEngramLayer):
                def pre_hook(_mod, args, kwargs):
                    raw_ids = self.sidecar._current_ids
                    if raw_ids is None:
                        return args, kwargs
                    cache_enabled = kwargs.get("use_cache") is not False
                    use_sess = (not self.sidecar.training) and (not torch.is_grad_enabled()) and cache_enabled
                    if args:
                        hidden = args[0]
                        delta = el(
                            hidden,
                            raw_ids,
                            session=self.sidecar._session,
                            use_session=use_sess,
                        )
                        return (hidden + delta,) + args[1:], kwargs
                    hidden = kwargs["hidden_states"]
                    delta = el(
                        hidden,
                        raw_ids,
                        session=self.sidecar._session,
                        use_session=use_sess,
                    )
                    new_kwargs = dict(kwargs)
                    new_kwargs["hidden_states"] = hidden + delta
                    return args, new_kwargs

                return pre_hook

            self._handles.append(backbone.layers[layer_id].register_forward_pre_hook(make_pre_hook(engram_layer), with_kwargs=True))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._backbone._edama_engram_attached = False
        self._backbone.__dict__.pop("_edama_active_sidecar_ref", None)
        self._backbone.__dict__.pop("_edama_static_runner", None)
        self.sidecar.reset_state()

    def __enter__(self) -> EngramAttachment:
        return self

    def __exit__(self, *_exc) -> None:
        self.remove()
