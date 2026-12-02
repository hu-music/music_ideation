from __future__ import annotations

import argparse
import csv
import subprocess
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import random
import os
import re
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

try:
    from anticipation.convert import events_to_midi
except Exception as exc:  # pragma: no cover
    events_to_midi = None
    EVENTS_TO_MIDI_IMPORT_ERROR = exc
else:
    EVENTS_TO_MIDI_IMPORT_ERROR = None

LLAMA_VOCAB_SIZE = 128256
AMT_GPT2_BOS_ID = 55026

try:
    from peft import LoraConfig, PeftModel, get_peft_model
except Exception as exc:  # pragma: no cover
    LoraConfig = None
    PeftModel = None
    get_peft_model = None
    PEFT_IMPORT_ERROR = exc
else:
    PEFT_IMPORT_ERROR = None


class SkillGatedCausalLM(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        skill_dim: int,
        hidden_size: int,
        skill_hidden_dim: int,
        skill_loss_weight: float,
        modulate_last_n_layers: int,
    ):
        super().__init__()
        self.base_model = base_model
        self.skill_dim = skill_dim
        self.hidden_size = hidden_size
        self.skill_loss_weight = skill_loss_weight
        self.modulate_last_n_layers = modulate_last_n_layers
        self.skill_gate = nn.Sequential(
            nn.Linear(skill_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.hidden_modulator = nn.Sequential(
            nn.Linear(hidden_size, skill_hidden_dim),
            nn.GELU(),
            nn.Linear(skill_hidden_dim, hidden_size),
        )
        self.skill_head = nn.Sequential(
            nn.Linear(hidden_size, skill_hidden_dim),
            nn.GELU(),
            nn.Linear(skill_hidden_dim, skill_dim),
        )
        self._current_skills = None
        self._current_text_lens = None
        self._current_attention_mask = None
        self._hooks = []
        self._register_modulation_hooks()

    def _get_attr_path(self, root: Any, path: str) -> Any | None:
        obj = root
        for part in path.split("."):
            if not hasattr(obj, part):
                return None
            obj = getattr(obj, part)
        return obj

    def _find_decoder_layers(self):
        paths = [
            "base_model.model.model.layers",
            "base_model.model.layers",
            "model.model.layers",
            "model.layers",
        ]
        for path in paths:
            layers = self._get_attr_path(self.base_model, path)
            if layers is not None:
                return layers
        raise ValueError("Could not locate decoder layers for skill gating hooks")

    def _register_modulation_hooks(self) -> None:
        layers = list(self._find_decoder_layers())
        if self.modulate_last_n_layers > 0:
            layers = layers[-self.modulate_last_n_layers :]
        for layer in layers:
            self._hooks.append(layer.register_forward_hook(self._modulation_hook))

    def _position_mask(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if self._current_text_lens is None:
            return torch.ones(bsz, seq_len, 1, dtype=hidden_states.dtype, device=hidden_states.device)
        positions = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        text_lens = self._current_text_lens.to(hidden_states.device).unsqueeze(1)
        if self._current_attention_mask is not None and self._current_attention_mask.shape[1] == seq_len:
            valid = self._current_attention_mask.to(hidden_states.device).bool()
            mask = (positions >= text_lens) & valid
        else:
            # During generation the cached sequence length can differ from the initial attention mask.
            # Those cached hidden states are newly generated positions, so they should all be modulated.
            mask = torch.ones(bsz, seq_len, dtype=torch.bool, device=hidden_states.device)
        return mask.to(hidden_states.dtype).unsqueeze(-1)

    def _modulation_hook(self, module, inputs, output):
        if self._current_skills is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        skills = self._current_skills.to(hidden.device)
        gate = self.skill_gate(skills).to(hidden.dtype).unsqueeze(1)
        delta = self.hidden_modulator(hidden)
        mask = self._position_mask(hidden)
        modulated = hidden + mask * gate * delta
        if isinstance(output, tuple):
            return (modulated,) + output[1:]
        return modulated

    def _set_context(self, skills, text_lens, attention_mask) -> None:
        self._current_skills = skills
        self._current_text_lens = text_lens
        self._current_attention_mask = attention_mask

    def _clear_context(self) -> None:
        self._current_skills = None
        self._current_text_lens = None
        self._current_attention_mask = None

    def _skill_loss(self, hidden_states: torch.Tensor, labels: torch.Tensor, skills: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = (labels != -100).to(hidden_states.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = (hidden_states * mask).sum(dim=1) / denom
        pred = self.skill_head(pooled.float())
        loss = torch.nn.functional.mse_loss(pred, skills.float())
        return loss, pred

    def forward(self, input_ids, labels, attention_mask, text_lens, skills):
        self._set_context(skills, text_lens, attention_mask)
        try:
            out = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                output_hidden_states=True,
                return_dict=True,
            )
            token_loss = out.loss
            skill_loss, _ = self._skill_loss(out.hidden_states[-1], labels, skills)
            total_loss = token_loss + self.skill_loss_weight * skill_loss
            return SimpleNamespace(loss=total_loss, token_loss=token_loss, skill_loss=skill_loss, logits=out.logits)
        finally:
            self._clear_context()

    @torch.no_grad()
    def generate_with_skill(self, input_ids, attention_mask, text_lens, skills, **kwargs):
        self._set_context(skills, text_lens, attention_mask)
        try:
            return self.base_model.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        finally:
            self._clear_context()


class LazySkillSFTDataset(Dataset):
    """JSONL dataset that stores byte offsets only, avoiding loading all 2048-token rows into RAM."""

    def __init__(self, path: Path, max_seq_len: int, max_examples: int = 0):
        self.path = Path(path)
        self.max_seq_len = int(max_seq_len)
        self.offsets: list[int] = []
        self._fh = None
        with self.path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("status") == "ok":
                    self.offsets.append(offset)
                    if max_examples and len(self.offsets) >= max_examples:
                        break
        if not self.offsets:
            raise ValueError(f"No ok rows in {path}")

    def __len__(self):
        return len(self.offsets)

    def _file(self):
        if self._fh is None:
            self._fh = self.path.open("rb")
        return self._fh

    def _read_row(self, idx: int) -> dict[str, Any]:
        fh = self._file()
        fh.seek(self.offsets[idx])
        return json.loads(fh.readline())

    def __getitem__(self, idx):
        row = self._read_row(idx)
        text_ids = [int(x) for x in row["text_input_ids"]]
        midi_bos = int(row["midi_bos_token_id"])
        midi_tokens = [int(x) for x in row["midi_token_ids"]]
        input_ids = text_ids + [midi_bos] + midi_tokens
        labels = [-100] * (len(text_ids) + 1) + midi_tokens
        if len(input_ids) > self.max_seq_len:
            input_ids = input_ids[: self.max_seq_len]
            labels = labels[: self.max_seq_len]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "text_len": torch.tensor(min(len(text_ids), len(input_ids)), dtype=torch.long),
            "skill": torch.tensor(row["skill"], dtype=torch.float32),
        }


@dataclass
class Collator:
    pad_token_id: int

    def __call__(self, batch):
        max_len = max(x["input_ids"].shape[0] for x in batch)
        input_ids = []
        labels = []
        masks = []
        text_lens = []
        skills = []
        for item in batch:
            n = item["input_ids"].shape[0]
            pad = max_len - n
            input_ids.append(torch.cat([item["input_ids"], torch.full((pad,), self.pad_token_id, dtype=torch.long)]))
            labels.append(torch.cat([item["labels"], torch.full((pad,), -100, dtype=torch.long)]))
            masks.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
            text_lens.append(item["text_len"])
            skills.append(item["skill"])
        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(masks),
            "text_lens": torch.stack(text_lens),
            "skills": torch.stack(skills),
        }


def setup_distributed(timeout_minutes: int = 120) -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        timeout = timedelta(minutes=int(timeout_minutes))
        try:
            dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"), timeout=timeout)
        except TypeError:
            dist.init_process_group(backend="nccl", timeout=timeout)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return distributed, rank, local_rank, world_size, device


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def unwrap_model(model: nn.Module) -> SkillGatedCausalLM:
    return model.module if isinstance(model, DDP) else model


def reduce_mean(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    if distributed:
        value = value.detach().clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    return value


def distributed_barrier(local_rank: int) -> None:
    try:
        dist.barrier(device_ids=[local_rank])
    except TypeError:
        dist.barrier()


def training_stop_step(schedule_steps: int, stop_after_step: int) -> int:
    if schedule_steps < 1 or stop_after_step < 0 or stop_after_step > schedule_steps:
        raise ValueError("Require 0 <= --stop-after-step <= the positive learning-rate schedule budget")
    return stop_after_step or schedule_steps


def save_checkpoint(
    model: nn.Module,
    out_dir: Path,
    args: argparse.Namespace,
    step: int,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> None:
    model = unwrap_model(model)
    ckpt = out_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.base_model.save_pretrained(ckpt / "lora_model")
    torch.save(
        {
            "skill_gate": model.skill_gate.state_dict(),
            "hidden_modulator": model.hidden_modulator.state_dict(),
            "skill_head": model.skill_head.state_dict(),
        },
        ckpt / "skill_modulator.pt",
    )
    if optimizer is not None or scheduler is not None:
        torch.save(
            {
                "step": int(step),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
            },
            ckpt / "training_state.pt",
        )
    meta = {
        "step": int(step),
        "skill_dim": int(model.skill_dim),
        "hidden_size": int(model.hidden_size),
        "skill_hidden_dim": int(args.skill_hidden_dim),
        "skill_loss_weight": float(args.skill_loss_weight),
        "modulate_last_n_layers": int(args.modulate_last_n_layers),
        "conditioning": "hidden_state_gating",
        "loss": "token_plus_skill_reconstruction",
        "base_model": args.model,
        "args": vars(args),
    }
    (ckpt / "skill_adapter_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_skill_checkpoint(model: SkillGatedCausalLM, checkpoint_dir: Path, device: torch.device) -> int:
    config_path = checkpoint_dir / "skill_adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing checkpoint config: {config_path}")
    meta = json.loads(config_path.read_text(encoding="utf-8"))
    skill_path = checkpoint_dir / "skill_modulator.pt"
    if not skill_path.exists():
        raise FileNotFoundError(f"Missing skill modulator checkpoint: {skill_path}")
    state = torch.load(skill_path, map_location=device)
    model.skill_gate.load_state_dict(state["skill_gate"])
    model.hidden_modulator.load_state_dict(state["hidden_modulator"])
    model.skill_head.load_state_dict(state["skill_head"])
    return int(meta.get("step", 0))


def load_training_state(
    checkpoint_dir: Path,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
) -> int | None:
    state_path = checkpoint_dir / "training_state.pt"
    if not state_path.exists():
        return None
    state = torch.load(state_path, map_location=device)
    if state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    return int(state.get("step", 0))


@torch.no_grad()
def evaluate_val_loss(model: nn.Module, loader: DataLoader, device: torch.device, dtype: torch.dtype, max_batches: int = 0) -> dict[str, float]:
    core = unwrap_model(model)
    was_training = core.training
    core.eval()
    vals, toks, sks = [], [], []
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            out = core(**batch)
        vals.append(float(out.loss.detach().cpu()))
        toks.append(float(out.token_loss.detach().cpu()))
        sks.append(float(out.skill_loss.detach().cpu()))
    if was_training:
        core.train()
    return {
        "val_loss": float(sum(vals) / max(len(vals), 1)),
        "val_token_loss": float(sum(toks) / max(len(toks), 1)),
        "val_skill_loss": float(sum(sks) / max(len(sks), 1)),
        "val_batches": int(len(vals)),
    }


DEFAULT_EVAL_PROMPTS = [
    "melodic cinematic electronic classical piece",
    "happy melodic pop electronic piece",
    "cinematic epic classical soundtrack piece",
    "meditative relaxing electronic ambient piece",
    "cinematic dark classical soundtrack piece",
]

P03E_SELECTED_METRICS = [
    "within_pairwise_dist",
    "across_centroid_dist",
    "within_prompt_coverage",
    "global_coverage",
    "top1",
    "top10",
]


def safe_name(text: str) -> str:
    import re
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip().lower()).strip("_")
    return s[:80] or "prompt"


def load_eval_prompts(args: argparse.Namespace) -> list[str]:
    if args.eval_prompts_file:
        prompts = []
        with Path(args.eval_prompts_file).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(line)
        return prompts[: int(args.eval_gen_prompts)]
    if args.eval_prompt_list:
        return [x.strip() for x in args.eval_prompt_list.split("||") if x.strip()][: int(args.eval_gen_prompts)]
    return DEFAULT_EVAL_PROMPTS[: int(args.eval_gen_prompts)]


def skill_columns(df: pd.DataFrame) -> list[str]:
    cols = sorted(
        [str(c) for c in df.columns if re.fullmatch(r"skill_\d+", str(c))],
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if not cols:
        raise ValueError(f"No skill_* columns found in {list(df.columns)}")
    return cols


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("[eval-cmd]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, check=True)


def build_eval_skill_bank(args: argparse.Namespace, out_dir: Path) -> Path:
    """Build a fixed 5C x 5A bank using the diffusion router selected by grid search.

    The bank is created once and then reused, so all training steps are comparable.
    """
    bank_path = Path(args.eval_skill_bank) if args.eval_skill_bank else out_dir / "eval_skill_bank_5C_5A.csv"
    if bank_path.exists():
        return bank_path.resolve()
    if not args.eval_router_dir:
        raise ValueError("--eval-router-dir is required when --eval-skill-bank does not exist")
    prompts = load_eval_prompts(args)
    tmp_root = out_dir / "eval_skill_bank_router_samples"
    tmp_root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for cidx, prompt in enumerate(prompts):
        prompt_dir = tmp_root / f"c{cidx:02d}_{safe_name(prompt)}"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, args.eval_router_script, "sample",
            "--router-dir", args.eval_router_dir,
            "--out-dir", str(prompt_dir),
            "--prompt", prompt,
            "--n-candidates", str(args.eval_router_candidates),
            "--k", str(args.eval_gen_skills_per_prompt),
            "--sample-steps", str(args.eval_router_sample_steps),
            "--eta", str(args.eval_router_eta),
            "--device", args.eval_router_device,
        ]
        run_cmd(cmd)
        csvs = sorted(prompt_dir.glob("generated_skills_*_k*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not csvs:
            raise FileNotFoundError(f"No generated_skills csv found in {prompt_dir}")
        df = pd.read_csv(csvs[0]).head(int(args.eval_gen_skills_per_prompt)).copy()
        skills = skill_columns(df)
        for sidx, row in df.iterrows():
            out = {
                "prompt_id": f"c{cidx:02d}",
                "prompt": prompt,
                "text": f"Intent: {prompt}.",
                "skill_idx": int(sidx),
            }
            for c in skills:
                out[c] = float(row[c])
            all_rows.append(out)
    bank = pd.DataFrame(all_rows)
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank.to_csv(bank_path, index=False)
    print(f"wrote eval skill bank: {bank_path}", flush=True)
    return bank_path.resolve()


def load_generation_specs_from_skill_bank(bank_path: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(bank_path)
    skills = skill_columns(df)
    specs = []
    for prompt_id, g in df.groupby("prompt_id", sort=True):
        g = g.sort_values("skill_idx")
        specs.append({
            "prompt_id": str(prompt_id),
            "text": str(g.iloc[0].get("text", f"Intent: {g.iloc[0]['prompt']}.")) + " ",
            "prompt": str(g.iloc[0].get("prompt", "")),
            "midi_bos_token_id": int(AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE),
            "skills": g[skills].astype(float).to_numpy().tolist(),
        })
    return specs


def save_midi_from_llama_tokens(new_tokens: list[int], midi_path: Path) -> tuple[str, str, int]:
    """Convert generated LLaMA token ids to MIDI event ids and save .mid."""
    event_ids = [int(t - LLAMA_VOCAB_SIZE) for t in new_tokens if int(t) >= LLAMA_VOCAB_SIZE]
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    if events_to_midi is None:
        return "error", f"events_to_midi import failed: {EVENTS_TO_MIDI_IMPORT_ERROR}", len(event_ids)
    if not event_ids:
        return "error", "ValueError: empty MIDI event sequence", len(event_ids)

    # Build candidate sequences by phase alignment only (no intra-triplet reordering).
    # This preserves relative local semantics and only drops at most the first 2 events.
    candidates: list[tuple[str, list[int]]] = []
    for shift in (0, 1, 2):
        if len(event_ids) <= shift:
            continue
        seq = event_ids[shift:]
        trim = len(seq) % 3
        if trim:
            seq = seq[: len(seq) - trim]
        if not seq:
            continue
        candidates.append((f"drop_prefix_{shift}", seq))

    last_exc: Exception | None = None
    try:
        for _, seq in candidates:
            try:
                midi_obj = events_to_midi(seq)
                midi_obj.save(str(midi_path))
                return "ok", "", len(event_ids)
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc
    except Exception as exc:
        return "error", f"{type(exc).__name__}: {exc}", len(event_ids)


def parse_p03e_metrics(raw_csv: Path, source_name: str) -> dict[str, float]:
    raw = pd.read_csv(raw_csv)
    out = {}
    for metric in P03E_SELECTED_METRICS:
        row = raw[(raw["Source"].astype(str) == source_name) & (raw["metric"].astype(str) == metric)]
        if len(row):
            val = row.iloc[0].get("value")
            try:
                out[f"p03e_{metric}"] = float(val)
            except Exception:
                out[f"p03e_{metric}"] = float("nan")
        else:
            out[f"p03e_{metric}"] = float("nan")
    return out


def parse_summary_metrics(summary_csv: Path, model_name: str, k: int) -> dict[str, float]:
    df = pd.read_csv(summary_csv)
    row = df[(df["model"].astype(str) == str(model_name)) & (df["k"].astype(int) == int(k))]
    if row.empty:
        return {"p03e_status": "error", "p03e_error": f"missing row for model={model_name}, k={k} in {summary_csv}"}
    r = row.iloc[0]
    out = {}
    for metric in P03E_SELECTED_METRICS:
        try:
            out[f"p03e_{metric}"] = float(r.get(metric, float("nan")))
        except Exception:
            out[f"p03e_{metric}"] = float("nan")
    return out


def run_p03e_pipeline(args: argparse.Namespace, step_dir: Path, model_name: str) -> dict[str, Any]:
    """Run p03b -> p03c -> p03e and return the selected p03e metrics."""
    if not args.eval_p03e:
        return {}
    required = [args.eval_human_report, args.eval_cluster_model]
    missing = [p for p in required if not p or not Path(p).exists()]
    if missing:
        return {"p03e_status": "skipped", "p03e_error": f"missing required paths: {missing}"}

    base_dir = step_dir / "p03e_eval"
    model_dir = base_dir / model_name
    manifest = model_dir / "generated_manifest.csv"
    path_features = model_dir / "path_features"
    assignments = model_dir / "path_cell_assignments"
    diversity = model_dir / "matched_human_diversity"

    try:
        run_cmd([
            sys.executable, args.eval_feature_script,
            "--manifest", str(manifest),
            "--human-report", args.eval_human_report,
            "--out-dir", str(path_features),
        ])
        run_cmd([
            sys.executable, args.eval_cell_script,
            "--matrix", str(path_features / "generated_path_feature_matrix.csv"),
            "--ids", str(path_features / "generated_path_feature_ids.csv"),
            "--cluster-model", args.eval_cluster_model,
            "--out-dir", str(assignments),
            "--prefix", f"{model_name}_general",
        ])
        cluster_dir = str(Path(args.eval_cluster_model).resolve().parent)
        summary_csv = diversity / "matched_summary_eval.csv"
        cmd = [
            sys.executable, args.eval_diversity_script,
            "--base-dir", str(base_dir),
            "--cluster-dir", cluster_dir,
            "--human-matrix", args.eval_human_matrix,
            "--human-ids", args.eval_human_ids,
            "--human-table", args.eval_human_table,
            "--models", model_name,
            "--k-list", str(args.eval_cell_k),
            "--num-groups", str(args.eval_gen_prompts),
            "--group-size", str(args.eval_gen_skills_per_prompt),
            "--human-trials", str(args.eval_human_trials),
            "--human-select-mode", args.eval_human_select_mode,
            "--out-csv", str(summary_csv),
        ]
        run_cmd(cmd)
        metrics = parse_summary_metrics(summary_csv, model_name, int(args.eval_cell_k))
        metrics.update({"p03e_status": "ok", "p03e_summary_csv": str(summary_csv)})
        return metrics
    except Exception as exc:
        return {"p03e_status": "error", "p03e_error": f"{type(exc).__name__}: {exc}"}


@torch.no_grad()
def evaluate_generation(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    specs: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    step: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Generate 5C x 5A MIDI and evaluate music-level diversity using p03e metrics."""
    core = unwrap_model(model)
    was_training = core.training
    core.eval()
    step_dir = out_dir / "eval_generations" / f"step_{step:06d}"
    model_name = f"step_{step:06d}"
    model_dir = step_dir / "p03e_eval" / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    jsonl_path = step_dir / "generation_tokens.jsonl"
    lengths = []
    ok_count = 0

    for pidx, spec in enumerate(specs):
        text = spec["text"]
        text_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        prompt_ids = text_ids + [int(spec.get("midi_bos_token_id", AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE))]
        for sidx, skill in enumerate(spec["skills"][: int(args.eval_gen_skills_per_prompt)]):
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            text_lens = torch.tensor([len(text_ids)], dtype=torch.long, device=device)
            skills = torch.tensor([skill], dtype=torch.float32, device=device)
            with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                output = core.generate_with_skill(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    text_lens=text_lens,
                    skills=skills,
                    max_new_tokens=int(args.eval_gen_max_new_tokens),
                    do_sample=True,
                    temperature=float(args.eval_temperature),
                    top_p=float(args.eval_top_p),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=getattr(tokenizer, "eos_token_id", None),
                )
            new_tokens = [int(x) for x in output[0, input_ids.shape[1] :].detach().cpu().tolist()]
            event_ids = [int(t - LLAMA_VOCAB_SIZE) for t in new_tokens if int(t) >= LLAMA_VOCAB_SIZE]
            midi_path = model_dir / "midi" / f"c{pidx:02d}_s{sidx:02d}.mid"
            status, error, event_len = save_midi_from_llama_tokens(new_tokens, midi_path)
            ok_count += int(status == "ok")
            lengths.append(event_len)
            manifest_rows.append({
                "sample_id": f"step{step:06d}_c{pidx:02d}_s{sidx:02d}",
                "model": model_name,
                "prompt_id": str(spec.get("prompt_id", f"c{pidx:02d}")),
                "family_id": str(spec.get("prompt_id", f"c{pidx:02d}")),
                "level": "skill",
                "sample_idx": int(sidx),
                "prompt": text,
                "constraints": "",
                "midi_path": str(midi_path),
                "status": status,
                "error": error,
                "elapsed_sec": 0.0,
                "generated_event_len": int(event_len),
                "generated_token_len": int(len(new_tokens)),
                "generated_token_ids": json.dumps(new_tokens, ensure_ascii=False),
                "generated_event_ids": json.dumps(event_ids, ensure_ascii=False),
            })
    pd.DataFrame(manifest_rows).to_csv(model_dir / "generated_manifest.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "gen_prompts": int(len(specs)),
        "gen_outputs": int(len(manifest_rows)),
        "gen_midi_ok": int(ok_count),
        "gen_midi_ok_rate": float(ok_count / max(len(manifest_rows), 1)),
        "gen_mean_event_len": float(np.mean(lengths)) if lengths else 0.0,
        "gen_manifest": str(model_dir / "generated_manifest.csv"),
    }
    report.update(run_p03e_pipeline(args, step_dir, model_name))
    if was_training:
        core.train()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MIDI-LLM with LoRA + skill gating + lazy JSONL + periodic val/generation eval.")
    parser.add_argument("--train-jsonl", default="outputs/p04_midillm_skill_sft_data/midillm_skill_sft.jsonl")
    parser.add_argument("--val-jsonl", default="", help="Optional validation JSONL. Should be split by source_row_id to avoid excerpt leakage.")
    parser.add_argument("--out-dir", default="outputs/p04_midillm_skill_lora")
    parser.add_argument("--model", default="slseanwu/MIDI-LLM_Llama-3.2-1B")
    parser.add_argument("--resume-from", default="", help="Optional p09 checkpoint directory, e.g. outputs/.../checkpoint-3000. --max-steps is interpreted as total target steps.")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--skill-dim", type=int, default=64)
    parser.add_argument("--skill-hidden-dim", type=int, default=512)
    parser.add_argument("--skill-loss-weight", type=float, default=0.1)
    parser.add_argument("--modulate-last-n-layers", type=int, default=8, help="0 means modulate all decoder layers.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--stop-after-step", type=int, default=0,
                        help="Stop at this absolute optimizer step without shortening the --max-steps LR schedule; 0 uses the full schedule.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--ddp-timeout-minutes", type=int, default=120, help="Process group timeout in minutes for DDP collectives.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--train-max-examples", type=int, default=0)
    parser.add_argument("--val-max-examples", type=int, default=1500)
    parser.add_argument("--eval-every", type=int, default=0, help="Run validation and generation eval every N optimizer steps; 0 disables.")
    parser.add_argument("--eval-val-max-batches", type=int, default=0, help="0 means all validation batches.")
    parser.add_argument("--eval-gen-prompts", type=int, default=5)
    parser.add_argument("--eval-gen-skills-per-prompt", type=int, default=5)
    parser.add_argument("--eval-gen-max-new-tokens", type=int, default=512)
    parser.add_argument("--eval-temperature", type=float, default=1.0)
    parser.add_argument("--eval-top-p", type=float, default=0.98)
    parser.add_argument("--eval-prompts-file", default="", help="Optional text file with one C prompt per line. Uses first eval-gen-prompts lines.")
    parser.add_argument("--eval-prompt-list", default="", help="Optional prompts separated by ||.")
    parser.add_argument("--eval-skill-bank", default="", help="Fixed CSV containing 5C x 5A skill vectors. If absent, it is built using the diffusion router.")
    parser.add_argument("--eval-router-script", default="p03_train_skill_router.py")
    parser.add_argument("--eval-router-dir", default="outputs/p03_grid_search_round2/h512_e150_T500_min2")
    parser.add_argument("--eval-router-candidates", type=int, default=256)
    parser.add_argument("--eval-router-sample-steps", type=int, default=50)
    parser.add_argument("--eval-router-eta", type=float, default=0.0)
    parser.add_argument("--eval-router-device", default="cuda")
    parser.add_argument("--eval-p03e", action="store_true", help="Run p03b/p03c/p03e music-feature diversity evaluation for generated MIDI.")
    parser.add_argument("--eval-feature-script", default="analysis01_extract_ai_piece_features.py")
    parser.add_argument("--eval-cell-script", default="analysis02_assign_ai_to_human_cells.py")
    parser.add_argument("--eval-diversity-script", default="analysis03_summary_from_assignments.py")
    parser.add_argument("--eval-human-report", default="outputs/p02_path_features_midi_only/path_feature_report.json")
    parser.add_argument("--eval-cluster-model", default="outputs/analysis00_path_cells_midi_only/path_cluster_model_k5000.joblib")
    parser.add_argument("--eval-cell-k", type=int, default=5000)
    parser.add_argument("--eval-human-matrix", default="outputs/p02_path_features_midi_only/path_feature_matrix.csv")
    parser.add_argument("--eval-human-ids", default="outputs/p02_path_features_midi_only/path_feature_ids.csv")
    parser.add_argument("--eval-human-assignments", default="outputs/analysis00_path_cells_midi_only/path_cluster_assignments_k5000.csv")
    parser.add_argument("--eval-human-table", default="outputs/p02_prompt_skill_table/prompt_skill_table.csv")
    parser.add_argument("--eval-human-trials", type=int, default=20)
    parser.add_argument("--eval-human-select-mode", choices=["random", "diverse"], default="random")
    parser.add_argument("--eval-at-start", action="store_true", help="Run one evaluation at step=0 before any optimizer updates.")
    args = parser.parse_args()

    if LoraConfig is None:
        raise ImportError(f"peft is required for LoRA training: {PEFT_IMPORT_ERROR}")

    distributed, rank, local_rank, world_size, device = setup_distributed(timeout_minutes=args.ddp_timeout_minutes)
    main_process = is_main_process(rank)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    out_dir = Path(args.out_dir).resolve()
    if main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        distributed_barrier(local_rank)

    tokenizer = AutoTokenizer.from_pretrained(args.model, pad_token="<|eot_id|>")
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    resume_dir = Path(args.resume_from).resolve() if args.resume_from else None
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True)
    if args.gradient_checkpointing and hasattr(base, "gradient_checkpointing_enable"):
        try:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base.gradient_checkpointing_enable()
        if hasattr(base.config, "use_cache"):
            base.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if resume_dir is not None:
        lora_dir = resume_dir / "lora_model"
        if not lora_dir.exists():
            raise FileNotFoundError(f"Missing LoRA checkpoint directory: {lora_dir}")
        if PeftModel is None:
            raise ImportError(f"peft PeftModel is required for --resume-from: {PEFT_IMPORT_ERROR}")
        base = PeftModel.from_pretrained(base, lora_dir, is_trainable=True)
    else:
        base = get_peft_model(base, lora_config)
    if main_process:
        base.print_trainable_parameters()
    hidden = int(base.config.hidden_size if hasattr(base, "config") else base.base_model.config.hidden_size)
    model = SkillGatedCausalLM(base, args.skill_dim, hidden, args.skill_hidden_dim, args.skill_loss_weight, args.modulate_last_n_layers).to(device)
    start_step = 0
    if resume_dir is not None:
        start_step = load_skill_checkpoint(model, resume_dir, device)
        if main_process:
            print(f"resumed model weights from {resume_dir} at step {start_step}", flush=True)
    model.train()
    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    dataset = LazySkillSFTDataset(Path(args.train_jsonl), args.max_seq_len, max_examples=args.train_max_examples)
    collator = Collator(pad_token_id=tokenizer.pad_token_id)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if distributed else None
    loader_kwargs = {}
    if args.dataloader_workers > 0:
        loader_kwargs.update(num_workers=args.dataloader_workers, prefetch_factor=args.prefetch_factor, persistent_workers=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler, collate_fn=collator, pin_memory=True, **loader_kwargs)

    val_loader = None
    gen_specs = []
    if main_process:
        val_examples = 0
        if args.val_jsonl:
            val_dataset = LazySkillSFTDataset(Path(args.val_jsonl), args.max_seq_len, max_examples=args.val_max_examples)
            val_examples = len(val_dataset)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, pin_memory=True)
        if args.eval_every > 0 and args.eval_gen_prompts > 0 and args.eval_gen_skills_per_prompt > 0:
            bank_path = build_eval_skill_bank(args, out_dir)
            gen_specs = load_generation_specs_from_skill_bank(bank_path)
        print(json.dumps({"val_examples": val_examples, "gen_eval_prompts": len(gen_specs)}, ensure_ascii=False))

    updates_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = int(updates_per_epoch * args.epochs) if args.max_steps <= 0 else args.max_steps
    stop_step = training_stop_step(total_steps, args.stop_after_step)
    if main_process:
        print(f"training_stop_step={stop_step} lr_schedule_steps={total_steps}", flush=True)
    warmup_steps = int(total_steps * args.warmup_ratio)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)

    step = int(start_step)
    micro_step = 0
    running, running_token, running_skill = [], [], []
    metrics_rows = []
    eval_metrics_path = out_dir / "eval_metrics.jsonl"
    if main_process and eval_metrics_path.exists():
        eval_metrics_path.unlink()
    loaded_training_step = None
    if resume_dir is not None:
        loaded_training_step = load_training_state(resume_dir, opt, sched, device)
        if loaded_training_step is not None:
            step = int(loaded_training_step)
            if main_process:
                print(f"resumed optimizer/scheduler state from {resume_dir} at step {step}", flush=True)
        elif main_process:
            print(f"WARNING: {resume_dir / 'training_state.pt'} not found; optimizer/scheduler will restart.", flush=True)
    if step >= stop_step:
        raise ValueError(f"resume step {step} is already >= training stop step {stop_step}.")
    opt.zero_grad(set_to_none=True)

    if args.eval_at_start and args.eval_every > 0:
        if distributed:
            distributed_barrier(local_rank)
        if main_process and (val_loader is not None or gen_specs):
            eval_row: dict[str, Any] = {"step": int(step)}
            if val_loader is not None:
                eval_row.update(evaluate_val_loss(model, val_loader, device, dtype, max_batches=args.eval_val_max_batches))
            if gen_specs:
                eval_row.update(
                    evaluate_generation(
                        model,
                        tokenizer,
                        gen_specs,
                        device,
                        dtype,
                        out_dir,
                        int(step),
                        args,
                    )
                )
            with eval_metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(eval_row, ensure_ascii=False) + "\n")
            print(json.dumps({"eval": eval_row}, ensure_ascii=False))
        if distributed:
            distributed_barrier(local_rank)

    for epoch in range(math.ceil(args.epochs)):
        if sampler is not None:
            sampler.set_epoch(epoch)
        progress = tqdm(loader, desc=f"epoch {epoch+1}", disable=not main_process)
        for batch in progress:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            micro_step += 1
            should_step = (micro_step % args.grad_accum) == 0
            sync_context = model.no_sync() if distributed and not should_step else nullcontext()
            with sync_context:
                with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                    out = model(**batch)
                    loss = out.loss / args.grad_accum
                loss.backward()

            loss_mean_tensor = reduce_mean(out.loss.detach(), distributed)
            token_mean_tensor = reduce_mean(out.token_loss.detach(), distributed)
            skill_mean_tensor = reduce_mean(out.skill_loss.detach(), distributed)
            running.append(float(loss_mean_tensor.cpu()))
            running_token.append(float(token_mean_tensor.cpu()))
            running_skill.append(float(skill_mean_tensor.cpu()))

            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if main_process and step % args.logging_steps == 0:
                    window = min(len(running), args.logging_steps * args.grad_accum)
                    loss_mean = sum(running[-window:]) / window
                    token_mean = sum(running_token[-window:]) / window
                    skill_mean = sum(running_skill[-window:]) / window
                    row = {"step": step, "loss": loss_mean, "token_loss": token_mean, "skill_loss": skill_mean}
                    metrics_rows.append(row)
                    print(f"step {step}/{stop_step} loss={loss_mean:.4f} token={token_mean:.4f} skill={skill_mean:.4f}")
                if main_process and args.save_steps > 0 and step % args.save_steps == 0:
                    save_checkpoint(model, out_dir, args, step, optimizer=opt, scheduler=sched)

                if args.eval_every > 0 and step % args.eval_every == 0:
                    if distributed:
                        distributed_barrier(local_rank)
                    if main_process and (val_loader is not None or gen_specs):
                        eval_row: dict[str, Any] = {"step": step}
                        if val_loader is not None:
                            eval_row.update(evaluate_val_loss(model, val_loader, device, dtype, max_batches=args.eval_val_max_batches))
                        if gen_specs:
                            eval_row.update(
                                evaluate_generation(
                                    model,
                                    tokenizer,
                                    gen_specs,
                                    device,
                                    dtype,
                                    out_dir,
                                    step,
                                    args,
                                )
                            )
                        with eval_metrics_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(eval_row, ensure_ascii=False) + "\n")
                        print(json.dumps({"eval": eval_row}, ensure_ascii=False))
                    if distributed:
                        distributed_barrier(local_rank)

                if step >= stop_step:
                    break
        if step >= stop_step:
            break

    if distributed:
        distributed_barrier(local_rank)
    if main_process:
        save_checkpoint(model, out_dir, args, step, optimizer=opt, scheduler=sched)
        tokenizer.save_pretrained(out_dir / "tokenizer")
        if metrics_rows:
            import pandas as pd
            pd.DataFrame(metrics_rows).to_csv(out_dir / "train_metrics.csv", index=False)
        report = {
            "train_jsonl": args.train_jsonl,
            "val_jsonl": args.val_jsonl,
            "steps": step,
            "lr_schedule_steps": total_steps,
            "training_stop_step": stop_step,
            "resume_from": str(resume_dir) if resume_dir is not None else "",
            "start_step": int(start_step),
            "examples": len(dataset),
            "out_dir": str(out_dir),
            "distributed": bool(distributed),
            "world_size": int(world_size),
            "per_device_batch_size": int(args.batch_size),
            "grad_accum": int(args.grad_accum),
            "effective_batch_size": int(args.batch_size * args.grad_accum * world_size),
            "eval_every": int(args.eval_every),
        }
        (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
