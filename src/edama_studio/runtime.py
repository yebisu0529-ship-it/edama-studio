from __future__ import annotations

import gc
import json
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from edama_ft.character_dataset import build_character_dataset, classify_uploaded_character_files, validate_lore_data
from edama_ft.compact_moe import load_compact_edama_model
from edama_ft.engram import EdamaEngramSidecar, _unwrap_backbone
from edama_ft.engram_edit import edit_engram_lore
from edama_ft.looped_lora import detach_looped_lora, get_looped_lora_controller, load_lora_adapter
from edama_ft.neon_character_kit import CharacterProfile, render_profile_system_prompt
from edama_ft.ternary_moe import load_ternary_edama_model
from edama_ft.train_lora import _is_prequantized_model_ref
from edama_ft.w4a8_moe import load_w4a8_edama_model
from edama_studio.compaction import (
    CompactionConfig,
    EpochAnchorStore,
    compact_rp_turns,
    normalize_incoming_messages,
    summarize_turns_with_llm,
)
from edama_studio.cpu_moe import install_hybrid_cpu_moe_patches, remove_hybrid_cpu_moe_patches
from edama_studio.kv_cache import HybridPrefixCache, KVCacheConfig
from edama_studio.presets import get_preset


class RuntimeState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    GENERATING = "generating"
    EDITING_ENGRAM = "editing_engram"
    TRAINING_LORA = "training_lora"
    ERROR = "error"


@dataclass
class TrainingJob:
    job_id: str
    slug: str
    status: str = "running"
    command: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    return_code: int | None = None
    output_dir: str = ""
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=120))

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "slug": self.slug,
            "status": self.status,
            "command": self.command,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "return_code": self.return_code,
            "output_dir": self.output_dir,
            "logs": list(self.logs),
        }


class RuntimeManager:
    def __init__(self, work_dir: Path | str | None = None) -> None:
        self.work_dir = Path(work_dir or "./work_edama_studio").resolve()
        self.chars_dir = self.work_dir / "characters"
        self.engram_dir_root = self.work_dir / "engrams"
        self.chars_dir.mkdir(parents=True, exist_ok=True)
        self.engram_dir_root.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._gen_lock = threading.Lock()
        self.abort_event = threading.Event()

        self.state = RuntimeState.UNLOADED
        self.last_error: str | None = None

        self.model: torch.nn.Module | None = None
        self.base_model_ref: torch.nn.Module | None = None
        self.tokenizer: Any = None
        self.sidecar: EdamaEngramSidecar | None = None

        self.model_id: str | None = None
        self.model_format: str | None = None
        self.resolved_model_dir: Path | None = None
        self.lora_path: str | None = None
        self.engram_path: str | None = None
        self.engram_cpu_offload: bool = True
        self.vram_budget_gib: float | None = None
        self.headroom_gib: float = 2.2
        self.hybrid_info: dict[str, Any] = {}
        self.last_gen_stats: dict[str, Any] = {}
        self.compaction_config = CompactionConfig()
        self.kv_cache_config = KVCacheConfig()
        self.prefix_cache = HybridPrefixCache(self.kv_cache_config)
        self.epoch_store = EpochAnchorStore()
        self.upstream_openai_url: str | None = None
        self.digest_cache: OrderedDict[str, str] = OrderedDict()
        self.jobs: dict[str, TrainingJob] = {}
        self._layer_map: list[dict[str, Any]] = []

    def _compute_layer_map(self) -> list[dict[str, Any]]:
        if self.model is None:
            return []
        try:
            backbone = _unwrap_backbone(self.model)
        except ValueError:
            return []
        block_types = list(getattr(backbone.config, "layers_block_type", ()))
        residency = self.hybrid_info.get("layer_residency", {})
        engram_layers = set(int(k) for k in self.sidecar.layers.keys()) if self.sidecar is not None else set()
        rows: list[dict[str, Any]] = []
        for idx in range(len(backbone.layers)):
            btype = block_types[idx] if idx < len(block_types) else "unknown"
            placement = "gpu"
            if btype == "moe":
                matched = None
                for key, val in residency.items():
                    if f".layers.{idx}." in key or key.endswith(f".layers.{idx}.mixer.experts"):
                        matched = val
                        break
                placement = matched or "gpu"
            rows.append(
                {
                    "layer": idx,
                    "type": btype,
                    "placement": placement,
                    "engram_hook": idx in engram_layers,
                }
            )
        return rows

    def attach_preloaded_model(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        *,
        model_id: str = "local-model",
        model_format: str = "bf16",
        sidecar: EdamaEngramSidecar | None = None,
        lora_path: str | None = None,
        engram_path: str | None = None,
        cpu_moe_threads: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.base_model_ref = model
            self.model = model
            self.tokenizer = tokenizer
            self.sidecar = sidecar
            self.model_id = model_id
            self.model_format = model_format
            self.lora_path = lora_path
            self.engram_path = engram_path
            self.hybrid_info = install_hybrid_cpu_moe_patches(model, num_threads=cpu_moe_threads)
            self.prefix_cache.invalidate()
            self._layer_map = self._compute_layer_map()
            self.state = RuntimeState.READY
            self.last_error = None
            return self.get_status()

    def _invalidate_decode_graphs(self) -> None:
        for obj in (self.model, self.base_model_ref):
            if obj is None:
                continue
            try:
                from edama_ft.engram import _unwrap_backbone

                bb = _unwrap_backbone(obj)
                if hasattr(bb, "_edama_static_runner"):
                    delattr(bb, "_edama_static_runner")
            except Exception:
                pass

    def _resolve_engram_offload(self, requested: bool | None) -> bool:
        import os

        env_ov = os.environ.get("EDAMA_ENGRAM_OFFLOAD", "").strip().lower()
        if env_ov in ("1", "true", "yes"):
            return True
        if env_ov in ("0", "false", "no"):
            return False
        if requested is False:
            return False
        if torch.cuda.is_available() and self.base_model_ref is not None:
            first_p = next(self.base_model_ref.parameters(), None)
            if first_p is not None and first_p.device.type == "cuda":
                free_gib = torch.cuda.mem_get_info(first_p.device)[0] / (1024**3)
                if free_gib >= 2.4:
                    return False
        return True if requested is None else bool(requested)

    def unload_model(self) -> dict[str, Any]:
        with self._lock:
            self.abort_event.set()
            self._invalidate_decode_graphs()
            if self.model is not None:
                try:
                    detach_looped_lora(self.model)
                except Exception:
                    pass
                try:
                    remove_hybrid_cpu_moe_patches(self.model)
                except Exception:
                    pass
            self.model = None
            self.base_model_ref = None
            self.tokenizer = None
            self.sidecar = None
            self.model_id = None
            self.model_format = None
            self.resolved_model_dir = None
            self.lora_path = None
            self.engram_path = None
            self.hybrid_info = {}
            self._layer_map = []
            self.prefix_cache.invalidate()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.state = RuntimeState.UNLOADED
            self.last_error = None
            return self.get_status()

    def load_model(
        self,
        model_id_or_path: str,
        *,
        vram_budget_gib: float | None = None,
        headroom_gib: float = 2.2,
        lora_path: str | None = None,
        engram_path: str | None = None,
        engram_cpu_offload: bool = True,
        cpu_moe_threads: int | None = None,
        cpu_only: bool = False,
        max_cpu_batch_tokens: int = 16,
    ) -> dict[str, Any]:
        preset = get_preset(model_id_or_path)
        if preset is not None and preset.runtime == "gguf_external":
            raise ValueError(
                f"{preset.hf_repo_id} は GGUF 形式のため llama.cpp / LM Studio 用です。"
                "Edama Studio では厳密3値化・W4A8・BF16 プリセットを選択してください。"
            )
        target_ref = preset.hf_repo_id if preset is not None else model_id_or_path

        with self._lock:
            self.unload_model()
            self.state = RuntimeState.LOADING
            self.last_error = None
            self.vram_budget_gib = vram_budget_gib
            self.headroom_gib = float(headroom_gib)
            self.engram_cpu_offload = bool(engram_cpu_offload)

        try:
            comp_dev = torch.device("cpu") if (cpu_only or not torch.cuda.is_available()) else torch.device("cuda:0")
            if preset is not None and preset.quant_kind in ("ternary", "w4a8", "bf16"):
                qkind = None if preset.quant_kind == "bf16" else preset.quant_kind
            else:
                qkind = _is_prequantized_model_ref(target_ref)
            if qkind == "ternary":
                model = load_ternary_edama_model(
                    target_ref,
                    vram_budget_gib=vram_budget_gib,
                    headroom_gib=headroom_gib,
                    device_index=0,
                    compute_device=comp_dev,
                )
                fmt = "ternary_q2_0"
                info = getattr(model, "_ternary_moe_info", {})
            elif qkind == "w4a8":
                model = load_w4a8_edama_model(
                    target_ref,
                    vram_budget_gib=vram_budget_gib,
                    headroom_gib=headroom_gib,
                    device_index=0,
                    compute_device=comp_dev,
                )
                fmt = "w4a8_g64"
                info = getattr(model, "_w4a8_moe_info", {})
            else:
                model = load_compact_edama_model(
                    target_ref,
                    vram_budget_gib=vram_budget_gib,
                    headroom_gib=headroom_gib,
                    low_vram=True,
                    group_size=64,
                    compute_device=comp_dev,
                )
                fmt = "int4_compact_from_bf16"
                info = getattr(model, "_compact_moe_info", {})

            tok_src = str(info.get("model_dir", target_ref)) if isinstance(info, dict) else target_ref
            tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)
            model.eval()

            hybrid_info = install_hybrid_cpu_moe_patches(
                model,
                num_threads=cpu_moe_threads,
                max_cpu_batch_tokens=max_cpu_batch_tokens,
            )
            with self._lock:
                self.base_model_ref = model
                self.model = model
                self.tokenizer = tokenizer
                self.model_id = target_ref
                self.model_format = fmt
                if Path(tok_src).is_dir():
                    self.resolved_model_dir = Path(tok_src)
                self.hybrid_info = hybrid_info
                self.lora_path = None
                self.engram_path = None
                self.sidecar = None

                if lora_path or engram_path:
                    self.switch_adapters(
                        lora_path=lora_path,
                        engram_path=engram_path,
                        engram_cpu_offload=engram_cpu_offload,
                    )
                self.prefix_cache.invalidate()
                self._layer_map = self._compute_layer_map()
                self.state = RuntimeState.READY
                return self.get_status()
        except BaseException as exc:
            with self._lock:
                self.state = RuntimeState.ERROR
                self.last_error = str(exc)
            raise

    def switch_adapters(
        self,
        lora_path: str | None = None,
        engram_path: str | None = None,
        engram_cpu_offload: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.base_model_ref is None:
                raise RuntimeError("モデルが読み込まれていません。")
            self._invalidate_decode_graphs()
            use_offload = self._resolve_engram_offload(
                self.engram_cpu_offload if engram_cpu_offload is None else bool(engram_cpu_offload)
            )

            if self.model is not None and self.model is not self.base_model_ref:
                detach_looped_lora(self.model)
                if hasattr(self.model, "unload"):
                    self.base_model_ref = self.model.unload()
                self.model = self.base_model_ref
                self.lora_path = None
            elif self.model is not None:
                detach_looped_lora(self.model)
                self.lora_path = None

            clean_lora = (lora_path or "").strip()
            if clean_lora:
                p = Path(clean_lora)
                if not p.is_dir():
                    raise FileNotFoundError(f"LoRA ディレクトリが見つかりません: {clean_lora}")
                self.model = load_lora_adapter(self.base_model_ref, p, is_trainable=False)
                self.model.eval()
                self.lora_path = str(p)
                if (
                    self.model is not self.base_model_ref
                    and hasattr(self.model, "generate")
                    and not getattr(self.model, "_edama_fast_gen_patched", False)
                ):
                    from edama_studio.fast_decode import fast_generate

                    orig_pgen = self.model.generate
                    self.model._edama_orig_generate = orig_pgen
                    self.model._edama_fast_gen_patched = True
                    m_ref = self.model

                    def _pgen(*ga, **gkw):
                        return fast_generate(m_ref, orig_pgen, *ga, **gkw)

                    self.model.generate = _pgen
            else:
                self.model = self.base_model_ref
                self.model.eval()

            clean_engram = (engram_path or "").strip()
            if clean_engram:
                ep = Path(clean_engram)
                if not ep.is_dir():
                    raise FileNotFoundError(f"Engram ディレクトリが見つかりません: {clean_engram}")
                sidecar = EdamaEngramSidecar.from_pretrained(ep, cpu_offload=use_offload)
                if torch.cuda.is_available() and next(self.base_model_ref.parameters()).device.type == "cuda":
                    sidecar.move_to_device(next(self.base_model_ref.parameters()).device, dtype=torch.bfloat16)
                sidecar.eval()
                self.sidecar = sidecar
                self.engram_path = str(ep)
                self.engram_cpu_offload = use_offload
            elif engram_path == "" or engram_path is None:
                self.sidecar = None
                self.engram_path = None

            self.prefix_cache.invalidate()
            self._layer_map = self._compute_layer_map()
            return self.get_status()

    def run_live_engram_edit(
        self,
        lore_data: dict[str, Any],
        *,
        base_engram_dir: str | None = None,
        output_name: str = "custom_engram",
        steps: int | None = None,
        lr: float | None = None,
        lambda_anchor: float | None = None,
        eval_every: int = 10,
    ) -> dict[str, Any]:
        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("モデルが読み込まれていません。")
            check = validate_lore_data(lore_data)
            if not check["valid"]:
                raise ValueError("char_lore.json の形式が不正です。")

            src_dir = Path(base_engram_dir) if base_engram_dir else None
            if src_dir is None or not src_dir.is_dir():
                detected = self._detect_default_base_engram_dir()
                if detected is not None:
                    src_dir = Path(detected)
                elif self.engram_path and Path(self.engram_path).is_dir():
                    src_dir = Path(self.engram_path)
            if src_dir is None or not src_dir.is_dir():
                raise FileNotFoundError("編集元となる未編集の adapters/edama-rp-engram ディレクトリを指定してください。")

            has_lora = bool(self.lora_path)
            eff_steps = (30 if has_lora else 60) if steps is None else int(steps)
            eff_lr = (0.02 if has_lora else 0.05) if lr is None else float(lr)
            eff_lambda = (2.0 if has_lora else 5.0) if lambda_anchor is None else float(lambda_anchor)

            self.state = RuntimeState.EDITING_ENGRAM
            dev = next(self.model.parameters()).device
            sidecar = EdamaEngramSidecar.from_pretrained(src_dir, cpu_offload=False)
            sidecar.move_to_device(dev, dtype=torch.bfloat16)

        try:
            report = edit_engram_lore(
                model=self.model,
                sidecar=sidecar,
                tokenizer=self.tokenizer,
                lore_data=lore_data,
                steps=eff_steps,
                lr=eff_lr,
                lambda_anchor=eff_lambda,
                eval_every=eval_every,
                rollback_on_degrade=True,
                device=dev,
            )
            safe_name = "".join(ch for ch in output_name if ch.isalnum() or ch in ("_", "-")) or "custom_engram"
            out_dir = self.engram_dir_root / safe_name
            sidecar.save_pretrained(out_dir, dtype=torch.bfloat16)
            self.tokenizer.save_pretrained(out_dir)
            (out_dir / "edit_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            with self._lock:
                if self.engram_cpu_offload and dev.type == "cuda":
                    sidecar = EdamaEngramSidecar.from_pretrained(out_dir, cpu_offload=True)
                    sidecar.move_to_device(dev, dtype=torch.bfloat16)
                sidecar.eval()
                self.sidecar = sidecar
                self.engram_path = str(out_dir)
                self._invalidate_decode_graphs()
                self.prefix_cache.invalidate()
                self._layer_map = self._compute_layer_map()
                self.state = RuntimeState.READY
            return {
                "output_dir": str(out_dir),
                "report": report,
                "status": self.get_status(),
            }
        except BaseException as exc:
            with self._lock:
                self.state = RuntimeState.READY if self.model is not None else RuntimeState.ERROR
                self.last_error = str(exc)
            raise

    def list_characters(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for d in sorted(self.chars_dir.iterdir()):
            if not d.is_dir():
                continue
            prof_p = d / "character_profile.json"
            if not prof_p.is_file():
                continue
            try:
                prof = CharacterProfile.from_json_file(prof_p)
                items.append(
                    {
                        "slug": d.name,
                        "name": prof.name,
                        "role_title": prof.role_title,
                        "first_person": prof.first_person,
                        "system_prompt": render_profile_system_prompt(prof, 0),
                        "profile": json.loads(prof_p.read_text(encoding="utf-8")),
                        "has_train": (d / "char_train.jsonl").is_file(),
                        "has_lore": (d / "char_lore.json").is_file(),
                        "lore": json.loads((d / "char_lore.json").read_text(encoding="utf-8"))
                        if (d / "char_lore.json").is_file()
                        else None,
                        "lora_dir": str(d / "lora") if (d / "lora" / "adapter_config.json").is_file() else None,
                        "engram_dir": str(d / "engram_edited")
                        if (d / "engram_edited" / "engram.safetensors").is_file()
                        else None,
                    }
                )
            except Exception:
                continue
        return items

    def save_character(self, slug: str, profile_dict: dict[str, Any], lore_dict: dict[str, Any] | None = None) -> dict[str, Any]:
        safe_slug = "".join(ch for ch in slug if ch.isalnum() or ch in ("_", "-")) or "character"
        char_dir = self.chars_dir / safe_slug
        char_dir.mkdir(parents=True, exist_ok=True)
        (char_dir / "character_profile.json").write_text(
            json.dumps(profile_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if lore_dict is not None:
            validate_lore_data(lore_dict)
            (char_dir / "char_lore.json").write_text(
                json.dumps(lore_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        return {"slug": safe_slug, "dir": str(char_dir), "characters": self.list_characters()}

    def import_character_files(self, slug: str, files: list[dict[str, str]]) -> dict[str, Any]:
        safe_slug = "".join(ch for ch in slug if ch.isalnum() or ch in ("_", "-")) or "character"
        char_dir = self.chars_dir / safe_slug
        upload_dir = char_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for entry in files:
            name = Path(entry["name"]).name
            content = entry["content"]
            dst = upload_dir / name
            dst.write_text(content, encoding="utf-8")
            saved_paths.append(dst)

        classified = classify_uploaded_character_files(saved_paths)
        prof: CharacterProfile | None = None
        if classified["profile_path"] is not None:
            prof_dst = char_dir / "character_profile.json"
            prof_dst.write_text(Path(classified["profile_path"]).read_text(encoding="utf-8-sig"), encoding="utf-8")
            prof = CharacterProfile.from_json_file(prof_dst)
        elif (char_dir / "character_profile.json").is_file():
            prof = CharacterProfile.from_json_file(char_dir / "character_profile.json")

        lore_summary = None
        lore_dst = char_dir / "char_lore.json"
        if classified["lore_path"] is not None:
            raw_lore = json.loads(Path(classified["lore_path"]).read_text(encoding="utf-8-sig"))
            lore_summary = validate_lore_data(raw_lore)
            lore_dst.write_text(json.dumps(raw_lore, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        dataset_report = None
        if classified["dialogue_paths"]:
            dataset_report = build_character_dataset(
                input_paths=classified["dialogue_paths"],
                output_dir=char_dir,
                profile=prof,
                tokenizer=self.tokenizer,
                lore_json_path=lore_dst if lore_dst.is_file() else None,
                max_seq_len=1024,
            )

        return {
            "slug": safe_slug,
            "classified": {
                "profile": str(classified["profile_path"]) if classified["profile_path"] else None,
                "lore": str(classified["lore_path"]) if classified["lore_path"] else None,
                "dialogues": [str(p) for p in classified["dialogue_paths"]],
            },
            "lore_summary": lore_summary,
            "dataset_report": dataset_report,
            "characters": self.list_characters(),
        }

    def start_lora_training_job(self, slug: str, *, lora_loops: int = 3, max_steps: int = 120) -> dict[str, Any]:
        safe_slug = "".join(ch for ch in slug if ch.isalnum() or ch in ("_", "-")) or "character"
        char_dir = self.chars_dir / safe_slug
        train_p = char_dir / "char_train.jsonl"
        val_p = char_dir / "char_val.jsonl"
        if not train_p.is_file() or not val_p.is_file():
            raise FileNotFoundError("先に口調データセットをインポートしてください。")
        base_ref = self.model_id or "StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary"
        out_dir = char_dir / "lora"
        job_id = f"train_{safe_slug}_{int(time.time())}"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "edama_ft.train_lora",
            "--base-model",
            base_ref,
            "--train-file",
            str(train_p),
            "--val-file",
            str(val_p),
            "--output-dir",
            str(out_dir),
            "--low-vram",
            "--vram-budget-gib",
            str(self.vram_budget_gib or 15.0),
            "--lora-r",
            "32",
            "--lora-alpha",
            "64",
            "--lora-loops",
            str(int(lora_loops)),
            "--max-seq-len",
            "1024",
            "--batch-size",
            "1",
            "--grad-accum",
            "4",
            "--lr",
            "2.5e-4",
            "--max-steps",
            str(int(max_steps)),
            "--eval-every",
            str(max(10, int(max_steps) // 2)),
            "--resume",
        ]
        job = TrainingJob(job_id=job_id, slug=safe_slug, command=cmd, output_dir=str(out_dir))
        self.jobs[job_id] = job

        def _runner() -> None:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    job.logs.append(line.rstrip())
                rc = proc.wait()
                job.return_code = rc
                job.status = "completed" if rc == 0 else "failed"
            except Exception as exc:
                job.logs.append(f"ERROR: {exc}")
                job.status = "failed"
                job.return_code = -1
            finally:
                job.finished_at = time.time()

        threading.Thread(target=_runner, daemon=True, name=job_id).start()
        return job.to_dict()

    def update_compaction_config(
        self,
        *,
        enabled: bool | None = None,
        mode: str | None = None,
        rp_max_input_tokens: int | None = None,
        novel_max_input_tokens: int | None = None,
        target_ratio: float | None = None,
        summary_budget_tokens: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self.compaction_config.enabled = bool(enabled)
            if mode is not None:
                if mode not in ("extractive", "sliding", "off"):
                    raise ValueError(f"Unsupported compaction mode: {mode!r}")
                self.compaction_config.mode = mode  # type: ignore[assignment]
                self.compaction_config.enabled = mode != "off"
            if rp_max_input_tokens is not None:
                self.compaction_config.rp_max_input_tokens = max(512, min(65536, int(rp_max_input_tokens)))
            if novel_max_input_tokens is not None:
                self.compaction_config.novel_max_input_tokens = max(512, min(65536, int(novel_max_input_tokens)))
            if target_ratio is not None:
                self.compaction_config.target_ratio = max(0.4, min(0.95, float(target_ratio)))
            if summary_budget_tokens is not None:
                self.compaction_config.summary_budget_tokens = max(64, min(2048, int(summary_budget_tokens)))
            self.epoch_store.clear()
            return self.compaction_config.to_dict()

    def update_kv_cache_config(
        self,
        *,
        enabled: bool | None = None,
        max_slots: int | None = None,
        cpu_offload_snapshots: bool | None = None,
        compress_kv_int8: bool | None = None,
        prefill_chunk_tokens: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self.kv_cache_config.enabled = bool(enabled)
            if max_slots is not None:
                self.kv_cache_config.max_slots = max(0, min(64, int(max_slots)))
            if cpu_offload_snapshots is not None:
                self.kv_cache_config.cpu_offload_snapshots = bool(cpu_offload_snapshots)
            if compress_kv_int8 is not None:
                self.kv_cache_config.compress_kv_int8 = bool(compress_kv_int8)
            if prefill_chunk_tokens is not None:
                self.kv_cache_config.prefill_chunk_tokens = max(0, min(8192, int(prefill_chunk_tokens)))
            return self.prefix_cache.update_config(self.kv_cache_config)

    def clear_kv_cache(self) -> dict[str, Any]:
        with self._lock:
            self.prefix_cache.invalidate()
            return self.prefix_cache.get_stats()

    def set_upstream_openai_url(self, url: str | None) -> str | None:
        with self._lock:
            clean = (url or "").strip().rstrip("/")
            if not clean:
                self.upstream_openai_url = None
                return None
            if not (clean.startswith("http://") or clean.startswith("https://")):
                raise ValueError(f"Unsupported upstream URL scheme ({clean!r})")
            for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
                if clean.endswith(suffix):
                    clean = clean[: -len(suffix)].rstrip("/")
                    break
            self.upstream_openai_url = clean
            return self.upstream_openai_url

    def compact_rp_history_llm(self, raw_msgs: list[dict[str, Any]], keep_recent_turns: int = 6) -> dict[str, Any]:
        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("モデルが読み込まれていません。")
            norm_turns, stripped_think, folded_mid = normalize_incoming_messages(raw_msgs)
            sys_turn = norm_turns[0]
            history = norm_turns[1:]
            if len(history) <= keep_recent_turns:
                return {
                    "summary": "",
                    "messages": [t.to_dict() for t in history],
                    "stats": {
                        "compacted": False,
                        "evicted_turns": 0,
                        "kept_turns": len(history),
                        "stripped_think_count": stripped_think,
                        "folded_mid_system_count": folded_mid,
                    },
                }
            evicted = history[:-keep_recent_turns]
            kept = history[-keep_recent_turns:]
            while len(kept) > 1 and kept[0].role == "assistant":
                evicted.append(kept.pop(0))
            model = self.model
            tokenizer = self.tokenizer
        summary = summarize_turns_with_llm(model, tokenizer, evicted, max_new_tokens=280)
        digest_block = f"[これまでの会話の要約]\n{summary}" if summary else ""
        comp_res = compact_rp_turns(
            [sys_turn] + kept,
            tokenizer,
            max_input_tokens=self.compaction_config.rp_max_input_tokens,
            target_ratio=self.compaction_config.target_ratio,
            mode="sliding",
            pinned_digest=digest_block,
            digest_cache=self.digest_cache,
        )
        out_msgs: list[dict[str, str]] = []
        if summary:
            out_msgs.append({"role": "user", "content": f"[これまでの会話の要約]\n{summary}"})
            out_msgs.append({"role": "assistant", "content": "承知しました。ここまでの経緯を踏まえて続けます。"})
        out_msgs.extend(t.to_dict() for t in kept)
        return {
            "summary": summary,
            "messages": out_msgs,
            "stats": {
                **comp_res.stats.to_dict(),
                "evicted_turns": len(evicted),
                "kept_turns": len(kept),
            },
        }

    def _detect_default_base_engram_dir(self) -> str | None:
        if self.resolved_model_dir is None:
            return None
        cand = self.resolved_model_dir / "adapters" / "edama-rp-engram"
        if (cand / "engram.safetensors").is_file() or cand.is_dir():
            return str(cand)
        return None

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            gpu_info: dict[str, Any] = {"available": False}
            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(0)
                alloc_b = torch.cuda.memory_allocated(0)
                res_b = torch.cuda.memory_reserved(0)
                gpu_info = {
                    "available": True,
                    "name": torch.cuda.get_device_name(0),
                    "allocated_gib": round(alloc_b / (1024**3), 3),
                    "reserved_gib": round(res_b / (1024**3), 3),
                    "free_gib": round(free_b / (1024**3), 3),
                    "total_gib": round(total_b / (1024**3), 3),
                }
            loop_ctrl = get_looped_lora_controller(self.model) if self.model is not None else None
            return {
                "state": self.state.value,
                "last_error": self.last_error,
                "model_id": self.model_id,
                "model_format": self.model_format,
                "lora_path": self.lora_path,
                "lora_loops": loop_ctrl.cfg.num_loops if loop_ctrl is not None else 1,
                "engram_path": self.engram_path,
                "default_base_engram_dir": self._detect_default_base_engram_dir(),
                "engram_cpu_offload": self.engram_cpu_offload,
                "vram_budget_gib": self.vram_budget_gib,
                "hybrid_engine": {
                    k: v for k, v in self.hybrid_info.items() if k != "layer_residency"
                },
                "gpu": gpu_info,
                "last_gen_stats": self.last_gen_stats,
                "compaction": self.compaction_config.to_dict(),
                "kv_cache": self.prefix_cache.get_stats(),
                "upstream_openai_url": self.upstream_openai_url,
                "layer_map": self._layer_map,
                "work_dir": str(self.work_dir),
            }
