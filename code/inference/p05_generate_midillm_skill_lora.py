from __future__ import annotations

import argparse
import sys
import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from anticipation.convert import events_to_midi
from transformers import AutoModelForCausalLM, AutoTokenizer

from conceptual_interpretations import generate_interpretations
from p04b_train_midillm_skill_lora import SkillGatedCausalLM

AMT_GPT2_BOS_ID = 55026
LLAMA_VOCAB_SIZE = 128256
MIDI_EVENT_VOCAB_SIZE = 55028
MIDI_SEPARATOR = 55025


def skill_columns(df: pd.DataFrame) -> list[str]:
    cols = sorted(
        [str(c) for c in df.columns if re.fullmatch(r"skill_\d+", str(c))],
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if not cols:
        raise ValueError("No skill_* columns found")
    return cols


def build_text(row, override_prompt: str) -> str:
    prompt = override_prompt.strip() if override_prompt.strip() else str(row.get("selection_prompt", "")).strip()
    if not prompt:
        prompt = str(row.get("caption", row.get("C_general_intent", "Compose music.")))
    return prompt + " "


def safe_name(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return s[:80] or "generation"


def load_prompts(prompts_file: str) -> list[str]:
    lines = Path(prompts_file).read_text(encoding="utf-8").splitlines()
    prompts = [x.strip() for x in lines if x.strip()]
    if not prompts:
        raise ValueError(f"No prompts found in {prompts_file}")
    return prompts


def load_prompts_from_json(prompts_json: str) -> list[str]:
    obj = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
    prompts: list[str] = []
    if isinstance(obj, dict):
        # expected format: {"prompts":[{"id":"G001","prompt":"..."}]}
        if isinstance(obj.get("prompts"), list):
            for item in obj["prompts"]:
                if isinstance(item, dict):
                    p = str(item.get("prompt", "")).strip()
                    if p:
                        prompts.append(p)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str):
                p = item.strip()
            elif isinstance(item, dict):
                p = str(item.get("prompt", "")).strip()
            else:
                p = ""
            if p:
                prompts.append(p)
    if not prompts:
        raise ValueError(f"No prompts found in {prompts_json}")
    return prompts


def run_cmd(cmd: list[str]) -> None:
    print("[cmd]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], check=True)


def build_selected_skills_via_router(
    prompts: list[str],
    router_script: str,
    router_dir: str,
    router_device: str,
    router_candidates: int,
    router_sample_steps: int,
    router_eta: float,
    skills_per_prompt: int,
    out_dir: Path,
    interpretation_model: str = "",
) -> Path:
    router_root = out_dir / "router_samples"
    router_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, prompt in enumerate(prompts, start=1):
        prompt_id = f"G{i:03d}"
        prompt_dir = router_root / f"{prompt_id}_{safe_name(prompt)}"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        conditions = generate_interpretations(prompt, skills_per_prompt, interpretation_model) if interpretation_model else [prompt]
        n_selected = 1 if interpretation_model else skills_per_prompt
        prior = []
        if interpretation_model:
            (prompt_dir / "conceptual_interpretations.json").write_text(
                json.dumps({"prompt": prompt, "model": interpretation_model, "interpretations": conditions}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        for idx, condition in enumerate(conditions):
            round_dir = prompt_dir / f"interpretation_{idx + 1:03d}" if interpretation_model else prompt_dir
            # A new directory prevents accidentally reading stale per-round CSVs.
            if interpretation_model:
                round_dir.mkdir(exist_ok=False)
            cmd = [
                sys.executable, router_script, "sample",
                "--router-dir", router_dir,
                "--out-dir", str(round_dir),
                "--prompt", condition,
                "--n-candidates", str(int(router_candidates)),
                "--k", str(int(n_selected)),
                "--sample-steps", str(int(router_sample_steps)),
                "--eta", str(float(router_eta)),
                "--device", router_device,
            ]
            if prior:
                prior_path = round_dir / "prior_skills.json"
                prior_path.write_text(json.dumps(prior), encoding="utf-8")
                cmd.extend(["--prior-skills", str(prior_path)])
            run_cmd(cmd)
            csvs = sorted(round_dir.glob("generated_skills_*_k*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not csvs:
                raise FileNotFoundError(f"No generated_skills csv found in {round_dir}")
            df = pd.read_csv(csvs[0]).head(n_selected).copy()
            df.insert(0, "prompt_id", prompt_id)
            df.insert(1, "sample_idx", list(range(idx, idx + len(df))))
            if interpretation_model:
                if len(df) != 1:
                    raise ValueError(f"Expected one routed skill for interpretation {idx + 1}")
                prior.append(df[skill_columns(df)].iloc[0].tolist())
                df["conceptual_interpretation"] = condition
                df["selection_rank"] = idx + 1
            if interpretation_model or "selection_prompt" not in df.columns:
                df["selection_prompt"] = prompt
            rows.append(df)
    merged = pd.concat(rows, ignore_index=True)
    out_csv = out_dir / f"selected_skills_router_k{int(skills_per_prompt)}.csv"
    merged.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} rows={len(merged)}")
    return out_csv


def save_generation(tokens: list[int], prompt: str, output_dir: Path, stem: str) -> bool:
    try:
        if not tokens:
            raise ValueError("empty MIDI token sequence")
        # Drop BOS/SEP/other non-event ids and keep only valid event-id range.
        events = [int(t) for t in tokens if 0 <= int(t) < MIDI_SEPARATOR and int(t) != AMT_GPT2_BOS_ID]
        # Keep full triplets only.
        events = events[: (len(events) // 3) * 3]
        if not events:
            raise ValueError("empty valid triplet events after filtering")
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        midi_obj = events_to_midi(events)
        midi_obj.save(str(output_dir / f"{stem}.mid"))
        return True
    except Exception as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        # Debug artifacts are written only for failed generations.
        (output_dir / f"{stem}_tokens.txt").write_text(
            "\n".join(str(int(t)) for t in tokens) + "\n",
            encoding="utf-8",
        )
        events_dbg = [int(t) for t in tokens if 0 <= int(t) < MIDI_SEPARATOR and int(t) != AMT_GPT2_BOS_ID]
        events_dbg = events_dbg[: (len(events_dbg) // 3) * 3]
        (output_dir / f"{stem}_events.filtered.txt").write_text(
            "\n".join(str(int(t)) for t in events_dbg) + "\n",
            encoding="utf-8",
        )
        (output_dir / f"{stem}_error.txt").write_text(
            f"{type(exc).__name__}: {exc}",
            encoding="utf-8",
        )
        return False


def extract_midi_tokens(raw_tokens: List[int]) -> List[int]:
    return [int(t - LLAMA_VOCAB_SIZE) for t in raw_tokens if int(t) >= LLAMA_VOCAB_SIZE]


def filter_event_tokens(tokens: List[int]) -> List[int]:
    events = [int(t) for t in tokens if 0 <= int(t) < MIDI_SEPARATOR and int(t) != AMT_GPT2_BOS_ID]
    return events[: (len(events) // 3) * 3]


def repetition_score(tokens: List[int], window_tokens: int) -> float:
    events = filter_event_tokens(tokens)
    if len(events) < max(window_tokens * 2, 24):
        return 0.0
    window = min(int(window_tokens), len(events) // 2)
    recent = np.asarray(events[-window:], dtype=np.int32)
    best_overlap = 0.0
    for start in range(0, len(events) - (2 * window) + 1, 3):
        prev = np.asarray(events[start : start + window], dtype=np.int32)
        overlap = float((prev == recent).mean())
        if overlap > best_overlap:
            best_overlap = overlap
    unique_ratio = float(len(set(recent.tolist())) / max(1, len(recent)))
    local_repeat = 1.0 - unique_ratio
    return max(best_overlap, local_repeat)


def build_skill_bank(selected: pd.DataFrame, skills: List[str]) -> Dict[str, List[np.ndarray]]:
    bank: Dict[str, List[np.ndarray]] = {}
    for prompt_id, group in selected.groupby("prompt_id", sort=False):
        bank[str(prompt_id)] = [
            group.loc[idx, skills].to_numpy(dtype=np.float32)
            for idx in group.index
        ]
    return bank


def nearest_skill_index(target: np.ndarray, skill_bank: List[np.ndarray]) -> int:
    dists = [float(np.linalg.norm(vec - target)) for vec in skill_bank]
    return int(np.argmin(np.asarray(dists, dtype=np.float32)))


def switch_skill_index(current_idx: int, skill_bank: List[np.ndarray]) -> int:
    if len(skill_bank) <= 1:
        return current_idx
    current = skill_bank[current_idx]
    best_idx = current_idx
    best_dist = float("inf")
    for idx, vec in enumerate(skill_bank):
        if idx == current_idx:
            continue
        dist = float(np.linalg.norm(vec - current))
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def sample_from_logits(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scores = logits / max(float(temperature), 1e-5)
    probs = torch.softmax(scores, dim=-1)
    if 0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cumulative > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        next_sorted = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, next_sorted)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_suffix_with_original_logic(
    model: SkillGatedCausalLM,
    tokenizer,
    text: str,
    skill_vec: np.ndarray,
    args: argparse.Namespace,
    prefix_shifted: List[int],
    max_new_tokens: int,
) -> List[int]:
    tok = tokenizer([text], return_tensors="pt", padding=True)
    ids = tok["input_ids"]
    attention_text = tok["attention_mask"]
    bos = torch.full((1, 1), AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE, dtype=torch.long)
    prefix_extra = torch.tensor([prefix_shifted], dtype=torch.long) if prefix_shifted else torch.empty((1, 0), dtype=torch.long)
    input_ids = torch.cat([ids, bos, prefix_extra], dim=1).cuda()
    attention = torch.ones_like(input_ids).cuda()
    text_lens = attention_text.sum(dim=1).to(dtype=torch.long).cuda()
    skill = torch.tensor(skill_vec.reshape(1, -1), dtype=torch.float32).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.generate_with_skill(
            input_ids=input_ids,
            attention_mask=attention,
            text_lens=text_lens,
            skills=skill,
            do_sample=True,
            max_new_tokens=int(max_new_tokens),
            temperature=args.temperature,
            top_p=args.top_p,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id,
        )
    seq = outputs[0].detach().cpu().tolist()
    suffix_shifted = [int(t) for t in seq[input_ids.shape[1] :]]
    return prefix_shifted + suffix_shifted


def first_switch_point(
    generated_shifted: List[int],
    interval: int,
    window_tokens: int,
    repetition_threshold: float,
    start_from: int,
) -> int:
    if interval <= 0:
        return -1
    start = max(interval, int(start_from))
    for checkpoint in range(start, len(generated_shifted) + 1, interval):
        midi_tokens = extract_midi_tokens(generated_shifted[:checkpoint])
        rep = repetition_score(midi_tokens, int(window_tokens))
        if rep > float(repetition_threshold):
            return checkpoint
    return -1


@torch.no_grad()
def generate_with_skill_switching(
    model: SkillGatedCausalLM,
    tokenizer,
    text: str,
    prompt_id: str,
    prompt_dir: Path,
    stem: str,
    initial_skill: np.ndarray,
    skill_bank: List[np.ndarray],
    selection_rank: int,
    sample_idx: int,
    args: argparse.Namespace,
) -> Dict[str, object]:
    interval = max(1, int(args.switch_interval))
    active_idx = nearest_skill_index(initial_skill, skill_bank)
    switch_count = 0
    switch_trace = [active_idx]
    prefix_shifted: List[int] = []
    consumed = 0
    next_check_start = interval

    full_generated = generate_suffix_with_original_logic(
        model=model,
        tokenizer=tokenizer,
        text=text,
        skill_vec=skill_bank[active_idx],
        args=args,
        prefix_shifted=prefix_shifted,
        max_new_tokens=int(args.max_new_tokens) - consumed,
    )
    switch_at = first_switch_point(
        generated_shifted=full_generated,
        interval=interval,
        window_tokens=int(args.switch_window_tokens),
        repetition_threshold=float(args.switch_repetition_threshold),
        start_from=next_check_start,
    )

    if switch_at < 0:
        midi_tokens = extract_midi_tokens(full_generated)
        ok = save_generation(midi_tokens, text, prompt_dir, stem)
        return {
            "prompt_id": prompt_id,
            "selection_rank": selection_rank,
            "sample_idx": sample_idx,
            "prompt": text,
            "output_dir": str(prompt_dir),
            "midi_path": str(prompt_dir / f"{stem}.mid"),
            "status": "ok" if ok else "error",
            "skill_switch_count": 0,
            "skill_switch_trace": str(active_idx),
        }

    generated_shifted = full_generated
    while switch_at >= 0 and consumed < int(args.max_new_tokens):
        prefix_shifted = generated_shifted[:switch_at]
        consumed = len(prefix_shifted)
        next_idx = switch_skill_index(active_idx, skill_bank)
        if next_idx == active_idx:
            break
        active_idx = next_idx
        switch_count += 1
        switch_trace.append(active_idx)
        next_check_start = consumed + interval
        generated_shifted = generate_suffix_with_original_logic(
            model=model,
            tokenizer=tokenizer,
            text=text,
            skill_vec=skill_bank[active_idx],
            args=args,
            prefix_shifted=prefix_shifted,
            max_new_tokens=int(args.max_new_tokens) - consumed,
        )
        switch_at = first_switch_point(
            generated_shifted=generated_shifted,
            interval=interval,
            window_tokens=int(args.switch_window_tokens),
            repetition_threshold=float(args.switch_repetition_threshold),
            start_from=next_check_start,
        )

    midi_tokens = extract_midi_tokens(generated_shifted[: int(args.max_new_tokens)])
    ok = save_generation(midi_tokens, text, prompt_dir, stem)
    return {
        "prompt_id": prompt_id,
        "selection_rank": selection_rank,
        "sample_idx": sample_idx,
        "prompt": text,
        "output_dir": str(prompt_dir),
        "midi_path": str(prompt_dir / f"{stem}.mid"),
        "status": "ok" if ok else "error",
        "skill_switch_count": int(switch_count),
        "skill_switch_trace": "|".join(str(x) for x in switch_trace),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MIDI with trained MIDI-LLM skill LoRA adapter.")
    parser.add_argument("--selected-skills", default="", help="CSV with selection_prompt + skill_* columns.")
    parser.add_argument("--prompts-file", default="", help="Optional text file with one prompt per line. If set, p10 calls router sampling and builds selected skills automatically.")
    parser.add_argument("--prompts-json", default="", help="Optional JSON file of prompts (e.g., prompts/general_prompts_50.json).")
    parser.add_argument("--selected-skills-cache", default="", help="Optional cache CSV path for router-selected skills. If file exists, reuse it and skip router; otherwise generate and save it.")
    parser.add_argument("--skills-per-prompt", type=int, default=20, help="Used with --prompts-file.")
    parser.add_argument("--router-script", default="p03_train_skill_router.py")
    parser.add_argument("--router-dir", default="outputs/p03_grid_search_round2/h512_e150_T500_min2")
    parser.add_argument("--router-device", default="cuda")
    parser.add_argument("--router-candidates", type=int, default=256)
    parser.add_argument("--router-sample-steps", type=int, default=50)
    parser.add_argument("--router-eta", type=float, default=0.0)
    parser.add_argument("--enable-conceptual-interpretation", action="store_true", help="Use DeepSeek to produce distinct MidiCaps-style router conditions.")
    parser.add_argument("--deepseek-model", default="deepseek-flash")
    parser.add_argument("--checkpoint", required=True, help="checkpoint-* directory from p09")
    parser.add_argument("--base-model", default="slseanwu/MIDI-LLM_Llama-3.2-1B")
    parser.add_argument("--out-dir", default="outputs/p05_midillm_skill_lora_generations")
    parser.add_argument("--user-prompt", default="")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.98)
    parser.add_argument("--max-new-tokens", type=int, default=2046)
    parser.add_argument("--n-outputs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--enable-skill-switching", action="store_true")
    parser.add_argument("--switch-interval", type=int, default=128)
    parser.add_argument("--switch-window-tokens", type=int, default=48)
    parser.add_argument("--switch-repetition-threshold", type=float, default=0.92)
    args = parser.parse_args()
    if args.enable_conceptual_interpretation and (args.selected_skills or args.selected_skills_cache):
        parser.error("Conceptual interpretation requires prompt input without preselected or cached skills.")

    ckpt = Path(args.checkpoint).resolve()
    cfg = json.loads((ckpt / "skill_adapter_config.json").read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.base_model,
            pad_token="<|eot_id|>",
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, pad_token="<|eot_id|>")
    try:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    from peft import PeftModel
    base = PeftModel.from_pretrained(base, ckpt / "lora_model")
    model = SkillGatedCausalLM(
        base,
        cfg["skill_dim"],
        cfg["hidden_size"],
        cfg.get("skill_hidden_dim", 512),
        cfg.get("skill_loss_weight", 0.0),
        cfg.get("modulate_last_n_layers", 8),
    ).cuda().eval()
    state = torch.load(ckpt / "skill_modulator.pt", map_location="cpu")
    model.skill_gate.load_state_dict(state["skill_gate"])
    model.hidden_modulator.load_state_dict(state["hidden_modulator"])
    model.skill_head.load_state_dict(state["skill_head"])
    model.skill_gate.cuda().to(dtype=torch.bfloat16).eval()
    model.hidden_modulator.cuda().to(dtype=torch.bfloat16).eval()
    model.skill_head.cuda().to(dtype=torch.bfloat16).eval()

    prompt_source_count = int(bool(args.prompts_file)) + int(bool(args.prompts_json))
    if not args.selected_skills and prompt_source_count == 0:
        raise ValueError("Provide either --selected-skills or one of --prompts-file / --prompts-json")
    if args.selected_skills and prompt_source_count > 0:
        raise ValueError("Use only one source: --selected-skills OR --prompts-file/--prompts-json")
    if prompt_source_count > 1:
        raise ValueError("Use only one of --prompts-file or --prompts-json")

    if args.prompts_file or args.prompts_json:
        cache_path = Path(args.selected_skills_cache) if args.selected_skills_cache else None
        if cache_path is not None and cache_path.exists():
            selected_skills_csv = cache_path
            print(f"reusing cached selected skills: {selected_skills_csv}")
        else:
            prompts = load_prompts(args.prompts_file) if args.prompts_file else load_prompts_from_json(args.prompts_json)
            built_csv = build_selected_skills_via_router(
                prompts=prompts,
                router_script=args.router_script,
                router_dir=args.router_dir,
                router_device=args.router_device,
                router_candidates=args.router_candidates,
                router_sample_steps=args.router_sample_steps,
                router_eta=args.router_eta,
                skills_per_prompt=args.skills_per_prompt,
                out_dir=out_dir,
                interpretation_model=args.deepseek_model if args.enable_conceptual_interpretation else "",
            )
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                pd.read_csv(built_csv).to_csv(cache_path, index=False)
                selected_skills_csv = cache_path
                print(f"cached selected skills to: {selected_skills_csv}")
            else:
                selected_skills_csv = built_csv
    else:
        selected_skills_csv = Path(args.selected_skills)

    selected = pd.read_csv(selected_skills_csv)
    if args.start_row:
        selected = selected.iloc[int(args.start_row):].copy()
    if args.max_rows is not None:
        selected = selected.head(args.max_rows).copy()
    skills = skill_columns(selected)
    skill_bank_by_prompt = build_skill_bank(selected, skills)
    manifest = []
    prompt_fallback_map: dict[str, str] = {}
    prompt_repeat_counter: dict[str, int] = {}

    rows = [row for _, row in selected.iterrows()]
    manifest_path = out_dir / "generated_manifest.csv"
    batch_size = max(1, int(args.batch_size))

    if args.enable_skill_switching:
        if args.batch_size != 1:
            print("skill switching enabled: using original generation logic per sample; --batch-size is ignored", flush=True)
        for idx, row in enumerate(rows):
            text = build_text(row, args.user_prompt)
            prompt_id = str(row.get("prompt_id", "")).strip()
            if not prompt_id:
                key = text.strip()
                if key not in prompt_fallback_map:
                    prompt_fallback_map[key] = f"G{len(prompt_fallback_map)+1:03d}"
                prompt_id = prompt_fallback_map[key]
            prompt_dir = out_dir / prompt_id
            if prompt_id not in prompt_repeat_counter:
                prompt_repeat_counter[prompt_id] = 0
            sample_idx_raw = row.get("sample_idx", "")
            try:
                row_repeat_base = int(sample_idx_raw)
            except Exception:
                row_repeat_base = prompt_repeat_counter[prompt_id]
            prompt_repeat_counter[prompt_id] = max(prompt_repeat_counter[prompt_id], row_repeat_base + args.n_outputs)
            base_skill = row[skills].to_numpy(dtype=np.float32)
            for j in range(int(args.n_outputs)):
                repeat_idx = row_repeat_base + j
                stem = f"{prompt_id}_r{repeat_idx:03d}"
                manifest.append(
                    generate_with_skill_switching(
                        model=model,
                        tokenizer=tokenizer,
                        text=text,
                        prompt_id=prompt_id,
                        prompt_dir=prompt_dir,
                        stem=stem,
                        initial_skill=base_skill,
                        skill_bank=skill_bank_by_prompt.get(prompt_id, [base_skill]),
                        selection_rank=row.get("selection_rank", idx + 1),
                        sample_idx=repeat_idx,
                        args=args,
                    )
                )
            if len(manifest) % 20 == 0 or idx + 1 == len(rows):
                pd.DataFrame(manifest).to_csv(manifest_path, index=False, quoting=csv.QUOTE_MINIMAL)
                print(f"progress {len(manifest)}/{len(rows) * args.n_outputs}", flush=True)
        pd.DataFrame(manifest).to_csv(manifest_path, index=False, quoting=csv.QUOTE_MINIMAL)
        print(f"wrote {out_dir / 'generated_manifest.csv'}")
        return

    for batch_start in range(0, len(rows), batch_size):
        batch_rows = rows[batch_start: batch_start + batch_size]
        batch_texts = []
        batch_prompt_ids = []
        batch_prompt_dirs = []
        batch_repeat_bases = []
        batch_selection_ranks = []
        batch_skills = []

        for local_idx, row in enumerate(batch_rows):
            text = build_text(row, args.user_prompt)
            prompt_id = str(row.get("prompt_id", "")).strip()
            if not prompt_id:
                key = text.strip()
                if key not in prompt_fallback_map:
                    prompt_fallback_map[key] = f"G{len(prompt_fallback_map)+1:03d}"
                prompt_id = prompt_fallback_map[key]
            prompt_dir = out_dir / prompt_id
            if prompt_id not in prompt_repeat_counter:
                prompt_repeat_counter[prompt_id] = 0

            sample_idx_raw = row.get("sample_idx", "")
            try:
                row_repeat_base = int(sample_idx_raw)
            except Exception:
                row_repeat_base = prompt_repeat_counter[prompt_id]
            prompt_repeat_counter[prompt_id] = max(prompt_repeat_counter[prompt_id], row_repeat_base + args.n_outputs)

            batch_texts.append(text)
            batch_prompt_ids.append(prompt_id)
            batch_prompt_dirs.append(prompt_dir)
            batch_repeat_bases.append(row_repeat_base)
            batch_selection_ranks.append(row.get("selection_rank", batch_start + local_idx + 1))
            batch_skills.append([float(row[c]) for c in skills])

        tok = tokenizer(batch_texts, return_tensors="pt", padding=True)
        ids = tok["input_ids"]
        attention_text = tok["attention_mask"]
        bos = torch.full((ids.shape[0], 1), AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE, dtype=torch.long)
        input_ids = torch.cat([ids, bos], dim=1).cuda()
        attention = torch.cat([attention_text, torch.ones((ids.shape[0], 1), dtype=attention_text.dtype)], dim=1).cuda()
        text_lens = attention_text.sum(dim=1).to(dtype=torch.long).cuda()
        skill = torch.tensor(batch_skills, dtype=torch.float32).cuda()

        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model.generate_with_skill(
                    input_ids=input_ids,
                    attention_mask=attention,
                    text_lens=text_lens,
                    skills=skill,
                    do_sample=True,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=args.n_outputs,
                    pad_token_id=tokenizer.pad_token_id,
                )

        for out_idx, seq in enumerate(outputs):
            src_idx = out_idx // args.n_outputs
            j = out_idx % args.n_outputs
            raw = seq.detach().cpu().tolist()
            midi_tokens = [int(t - LLAMA_VOCAB_SIZE) for t in raw if int(t) >= LLAMA_VOCAB_SIZE]
            prompt_id = batch_prompt_ids[src_idx]
            prompt_dir = batch_prompt_dirs[src_idx]
            text = batch_texts[src_idx]
            repeat_idx = batch_repeat_bases[src_idx] + j
            stem = f"{prompt_id}_r{repeat_idx:03d}"
            ok = save_generation(midi_tokens, text, prompt_dir, stem)
            manifest.append({
                "prompt_id": prompt_id,
                "selection_rank": batch_selection_ranks[src_idx],
                "sample_idx": repeat_idx,
                "prompt": text,
                "output_dir": str(prompt_dir),
                "midi_path": str(prompt_dir / f"{stem}.mid"),
                "status": "ok" if ok else "error",
            })

        if len(manifest) % max(batch_size, 20) == 0 or (batch_start + batch_size) >= len(rows):
            pd.DataFrame(manifest).to_csv(manifest_path, index=False, quoting=csv.QUOTE_MINIMAL)
            print(f"progress {len(manifest)}/{len(rows) * args.n_outputs}", flush=True)

    pd.DataFrame(manifest).to_csv(manifest_path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"wrote {out_dir / 'generated_manifest.csv'}")


if __name__ == "__main__":
    main()
