from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import json
import random
from pathlib import Path
import re
from typing import Any

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

try:
    from anticipation.convert import midi_to_events, events_to_midi
except Exception as exc:  # pragma: no cover
    midi_to_events = None
    events_to_midi = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None
try:
    from anticipation.vocab import VOCAB_SIZE as MIDI_EVENT_VOCAB_SIZE, CONTROL_OFFSET, SEPARATOR
except Exception:
    MIDI_EVENT_VOCAB_SIZE = 55028
    CONTROL_OFFSET = 27513
    SEPARATOR = 55025

LLAMA_VOCAB_SIZE = 128256
AMT_GPT2_BOS_ID = 55026
TIME_OFFSET = 0
DUR_OFFSET = 10000
NOTE_OFFSET = 11000
MAX_PITCH = 128
MAX_INSTR = 129
NOTE_HI = NOTE_OFFSET + MAX_PITCH * MAX_INSTR


def skill_columns(df: pd.DataFrame) -> list[str]:
    cols = sorted(
        [str(c) for c in df.columns if re.fullmatch(r"skill_\d+", str(c))],
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if not cols:
        raise ValueError("No skill_* columns found")
    return cols


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("|", ", ").strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def resolve_midi_path(location: str, midi_root: Path) -> Path:
    path = Path(str(location))
    if path.is_absolute():
        return path
    candidates = [
        midi_root / path,
        midi_root / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def build_text(row: pd.Series, mode: str) -> str:
    """Build the textual condition for MIDI-LLM.

    Modes:
      caption: original MidiCaps caption.
      c:      general intent only. Recommended for C + A training.
      ci:     general intent + instrumentation.
      ciu:    general intent + instrumentation + atmosphere/residual.
      criu:   full structured condition, kept for compatibility.
    """
    if mode == "caption":
        text = clean_value(row.get("caption", ""))

    elif mode == "c":
        intent = clean_value(row.get("C_general_intent", ""))
        text = f"Intent: {intent}." if intent else ""

    elif mode == "ci":
        parts = []
        intent = clean_value(row.get("C_general_intent", ""))
        inst = clean_value(row.get("I_instrumentation", ""))
        if intent:
            parts.append(f"Intent: {intent}.")
        if inst:
            parts.append(f"Instrumentation: {inst}.")
        text = " ".join(parts)

    elif mode == "ciu":
        parts = []
        for label, col in [
            ("Intent", "C_general_intent"),
            ("Instrumentation", "I_instrumentation"),
            ("Atmosphere", "U_residual_instruction"),
        ]:
            value = clean_value(row.get(col, ""))
            if value:
                parts.append(f"{label}: {value}.")
        text = " ".join(parts)

    elif mode == "criu":
        parts = []
        for label, col in [
            ("Intent", "C_general_intent"),
            ("Hard constraints", "R_hard_constraints"),
            ("Soft constraints", "R_soft_constraints"),
            ("Instrumentation", "I_instrumentation"),
            ("Atmosphere", "U_residual_instruction"),
        ]:
            value = clean_value(row.get(col, ""))
            if value:
                parts.append(f"{label}: {value}.")
        text = " ".join(parts)

    else:
        raise ValueError(f"Unknown text mode: {mode}")

    if not text:
        raise ValueError(f"empty text for mode={mode}")
    return text + " "


def tokenize_midi(midi_path: Path) -> list[int]:
    if midi_to_events is None:
        raise ImportError(f"Could not import anticipation.convert.midi_to_events: {IMPORT_ERROR}")
    return [int(x) for x in midi_to_events(str(midi_path))]


def excerpt_starts(length: int, window: int, mode: str, num_excerpts: int) -> list[int]:
    if window <= 0 or length <= window or mode == "truncate":
        return [0]
    if num_excerpts <= 1:
        return [0]

    # Fixed multi-window schedule. For num_excerpts=3 this yields
    # approximately 0%, 25%, and 50% starts; for 4 it yields 0/25/50/75%.
    max_start = max(length - window, 0)
    fractions = [0.0, 0.25, 0.50, 0.75]
    if num_excerpts > len(fractions):
        fractions.extend(i / max(num_excerpts, 1) for i in range(len(fractions), num_excerpts))
    starts = [min(int(round(length * frac)), max_start) for frac in fractions[:num_excerpts]]

    unique_starts: list[int] = []
    for start in starts:
        if start not in unique_starts:
            unique_starts.append(start)
    return unique_starts or [0]


def make_excerpts(events: list[int], max_midi_tokens: int, mode: str, num_excerpts: int) -> list[dict[str, Any]]:
    if not events:
        return []
    if max_midi_tokens <= 0:
        return [
            {
                "excerpt_idx": 0,
                "excerpt_start": 0,
                "excerpt_end": len(events),
                "events": events,
            }
        ]
    starts = excerpt_starts(len(events), max_midi_tokens, mode, num_excerpts)
    excerpts = []
    for idx, start in enumerate(starts):
        start = max(0, int(start) - (int(start) % 3))
        end = min(start + max_midi_tokens, len(events))
        end = end - (end - start) % 3
        if end <= start:
            continue
        excerpts.append(
            {
                "excerpt_idx": idx,
                "excerpt_start": int(start),
                "excerpt_end": int(end),
                "events": events[start:end],
            }
        )
    return excerpts


def to_base_event_id(e: int) -> int:
    if e >= CONTROL_OFFSET and e != SEPARATOR:
        return e - CONTROL_OFFSET
    return e


def _is_duration_token(base_e: int) -> bool:
    return DUR_OFFSET <= base_e < NOTE_OFFSET


def _is_note_token(base_e: int) -> bool:
    return NOTE_OFFSET <= base_e < NOTE_HI


def phase_score(events: list[int], shift: int) -> int:
    seq = events[shift:]
    seq = seq[: (len(seq) // 3) * 3]
    score = 0
    for i in range(0, len(seq), 3):
        t, d, n = seq[i], seq[i + 1], seq[i + 2]
        bt, bd, bn = to_base_event_id(int(t)), to_base_event_id(int(d)), to_base_event_id(int(n))
        if bn == SEPARATOR and bt == SEPARATOR and bd == SEPARATOR:
            score += 1
            continue
        if bt >= TIME_OFFSET and _is_duration_token(bd) and _is_note_token(bn):
            score += 1
    return score


def align_and_filter_events(events: list[int]) -> tuple[list[int], dict[str, int]]:
    """Keep only model-recognizable event ids, align triplet phase, and trim to full triplets."""
    stats = {
        "dropped_out_of_vocab": 0,
        "phase_shift": 0,
        "trim_tail": 0,
    }
    kept = []
    for e in events:
        e = int(e)
        if 0 <= e < MIDI_EVENT_VOCAB_SIZE:
            kept.append(e)
        else:
            stats["dropped_out_of_vocab"] += 1
    if not kept:
        return [], stats

    best_shift = 0
    best_score = -1
    for s in (0, 1, 2):
        sc = phase_score(kept, s)
        if sc > best_score:
            best_score = sc
            best_shift = s
    if best_shift > 0:
        kept = kept[best_shift:]
        stats["phase_shift"] = best_shift

    trim = len(kept) % 3
    if trim:
        kept = kept[: len(kept) - trim]
        stats["trim_tail"] = trim
    return kept, stats


def classify_event(e: int, pos: int) -> str:
    """Classify an event token by position-aware role for reporting."""
    base = to_base_event_id(int(e))
    if base == SEPARATOR:
        return "separator"
    if pos == 0:
        if base >= TIME_OFFSET:
            return "time"
        return "other_pos0"
    if pos == 1:
        if _is_duration_token(base):
            return "duration"
        return "other_pos1"
    if pos == 2:
        if _is_note_token(base):
            return "note"
        return "other_pos2"
    return "other"


def write_train_val_split(
    out_jsonl: Path,
    out_dir: Path,
    val_mid_count: int,
    val_target_examples: int,
    split_seed: int,
) -> dict[str, Any]:
    """Split by source_row_id with two-pass streaming to avoid high RAM usage."""
    mids_set: set[str] = set()
    with out_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            x = json.loads(line)
            if x.get("status") != "ok":
                continue
            mids_set.add(str(x.get("source_row_id", x.get("row_id", ""))))

    mids = sorted(mids_set)
    rng = random.Random(int(split_seed))
    rng.shuffle(mids)
    val_mids = set(mids[: min(len(mids), int(val_mid_count))])

    train_path = out_dir / "train.valid.jsonl"
    val_path = out_dir / "val.valid.jsonl"

    train_examples = 0
    val_examples = 0
    with out_jsonl.open("r", encoding="utf-8") as fi, train_path.open("w", encoding="utf-8") as ft, val_path.open("w", encoding="utf-8") as fv:
        for line in fi:
            if not line.strip():
                continue
            x = json.loads(line)
            if x.get("status") != "ok":
                continue
            mid = str(x.get("source_row_id", x.get("row_id", "")))
            if mid in val_mids:
                fv.write(json.dumps(x, ensure_ascii=False) + "\n")
                val_examples += 1
            else:
                ft.write(json.dumps(x, ensure_ascii=False) + "\n")
                train_examples += 1

    return {
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        "train_examples": int(train_examples),
        "val_examples": int(val_examples),
        "val_mid_count_requested": int(val_mid_count),
        "val_target_examples_requested": int(val_target_examples),
        "val_mid_count_selected": int(len(val_mids)),
    }

def prepare_midi_excerpts_task(task: dict[str, Any]) -> dict[str, Any]:
    row_id = str(task["row_id"])
    location = str(task["location"])
    midi_root = Path(str(task["midi_root"]))
    try:
        midi_path = resolve_midi_path(location, midi_root)
        if not midi_path.exists():
            raise FileNotFoundError(midi_path)
        full_midi_events_raw = tokenize_midi(midi_path)
        full_midi_events, align_stats = align_and_filter_events(full_midi_events_raw)
        if not full_midi_events:
            raise ValueError("empty midi event sequence")
        # Gate samples by actual roundtrip decodeability.
        events_to_midi(full_midi_events)
        excerpts = make_excerpts(
            full_midi_events,
            int(task["max_midi_tokens"]),
            str(task["excerpt_mode"]),
            int(task["num_excerpts"]),
        )
        if not excerpts:
            raise ValueError("empty excerpt list")
        return {
            "row_id": row_id,
            "location": location,
            "status": "ok",
            "error": "",
            "midi_path": str(midi_path),
            "original_midi_len_raw": int(len(full_midi_events_raw)),
            "original_midi_len": int(len(full_midi_events)),
            "align_stats": align_stats,
            "excerpts": excerpts,
        }
    except Exception as exc:
        return {
            "row_id": row_id,
            "location": location,
            "status": "error",
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {exc}",
            "resolved_midi_path": str(resolve_midi_path(location, midi_root)),
            "excerpts": [],
        }

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 7 data prep: tokenize MidiCaps MIDI and align text + skill vectors for MIDI-LLM skill SFT."
    )
    parser.add_argument("--table", default="outputs/p02_prompt_skill_table/prompt_skill_table.csv")
    parser.add_argument("--midi-root", required=True)
    parser.add_argument("--out-dir", default="outputs/p04_midillm_skill_sft_data")
    parser.add_argument("--model", default="slseanwu/MIDI-LLM_Llama-3.2-1B")
    parser.add_argument(
        "--text-mode",
        choices=["caption", "c", "ci", "ciu", "criu"],
        default="caption",
        help="caption=raw prompt; c=Intent only; ci=Intent+Instrumentation; ciu=Intent+Instrumentation+Atmosphere; criu=full structured condition.",
    )
    parser.add_argument("--max-text-tokens", type=int, default=512)
    parser.add_argument("--max-midi-tokens", type=int, default=1536)
    parser.add_argument(
        "--excerpt-mode",
        choices=["truncate", "multi"],
        default="truncate",
        help="truncate keeps the original single prefix window; multi emits fixed multi-window excerpts for long MIDI.",
    )
    parser.add_argument("--num-excerpts", type=int, default=3, help="Maximum excerpts per MIDI when --excerpt-mode multi.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel MIDI tokenization workers. Use 1 for sequential processing.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--write-split", action="store_true", help="Also write train.valid.jsonl and val.valid.jsonl from produced examples.")
    parser.add_argument("--val-mid-count", type=int, default=500, help="Number of unique source MIDI files in val split.")
    parser.add_argument("--val-target-examples", type=int, default=1500, help="Target number of val examples.")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    table_path = Path(args.table).resolve()
    midi_root = Path(args.midi_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "midillm_skill_sft.jsonl"
    report_path = out_dir / "midillm_skill_sft_report.json"

    if midi_to_events is None:
        raise ImportError(
            "Could not import anticipation.convert.midi_to_events. "
            "Install the same Anticipation dependency used by MIDI-LLM, for example: "
            "pip install git+https://github.com/jthickstun/anticipation.git@af37397922665a0fb8d474d7988b0f3755a38d45. "
            f"Original import error: {IMPORT_ERROR}"
        )
    if events_to_midi is None:
        raise ImportError(
            "Could not import anticipation.convert.events_to_midi. "
            f"Original import error: {IMPORT_ERROR}"
        )

    df = pd.read_csv(table_path)
    skills = skill_columns(df)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    done = set()
    if args.resume and out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    done.add(str(item.get("example_id", item.get("row_id"))))

    tokenizer = AutoTokenizer.from_pretrained(args.model, pad_token="<|eot_id|>")
    ok = 0
    err = 0
    skipped = 0
    error_counts: Counter[str] = Counter()
    first_errors = []
    first_ok_preview: dict[str, Any] | None = None
    align_aggregate: Counter[str] = Counter()
    token_role_counts: Counter[str] = Counter()
    non_tdn_position_counts: Counter[str] = Counter()
    non_tdn_token_examples: list[dict[str, Any]] = []

    mode = "a" if args.resume else "w"
    with out_jsonl.open(mode, encoding="utf-8") as out:
        # Build + process tasks in streaming mode to keep RAM bounded.
        def build_task(row: pd.Series) -> dict[str, Any]:
            row_id_local = str(row.get("row_id", ""))
            text_local = build_text(row, args.text_mode)
            text_ids_local = tokenizer(
                text_local,
                add_special_tokens=True,
                truncation=True,
                max_length=args.max_text_tokens,
            )["input_ids"]
            skill_local = [float(row[c]) for c in skills]
            return {
                "row_id": row_id_local,
                "location": str(row.get("location", "")),
                "midi_root": str(midi_root),
                "max_midi_tokens": int(args.max_midi_tokens),
                "excerpt_mode": args.excerpt_mode,
                "num_excerpts": int(args.num_excerpts),
                "text": text_local,
                "text_input_ids": [int(x) for x in text_ids_local],
                "skill": skill_local,
            }

        if args.workers <= 1:
            for _, row in tqdm(df.iterrows(), total=len(df), desc="Preparing+Tokenizing MIDI"):
                row_id = str(row.get("row_id", ""))
                if args.excerpt_mode == "truncate" and row_id in done:
                    skipped += 1
                    continue
                try:
                    task = build_task(row)
                except Exception as exc:
                    error_counts[type(exc).__name__] += 1
                    if len(first_errors) < 10:
                        first_errors.append(
                            {
                                "row_id": row_id,
                                "location": str(row.get("location", "")),
                                "resolved_midi_path": str(resolve_midi_path(str(row.get("location", "")), midi_root)),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    err += 1
                    out.write(
                        json.dumps(
                            {
                                "row_id": row_id,
                                "location": row.get("location", ""),
                                "status": "error",
                                "error": f"{type(exc).__name__}: {exc}",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue
                write_result(task, prepare_midi_excerpts_task(task))
        else:
            max_inflight = max(int(args.workers) * 4, 16)
            pending: dict[Any, dict[str, Any]] = {}
            pbar = tqdm(total=len(df), desc="Preparing+Tokenizing MIDI")
            try:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for _, row in df.iterrows():
                        row_id = str(row.get("row_id", ""))
                        if args.excerpt_mode == "truncate" and row_id in done:
                            skipped += 1
                            pbar.update(1)
                            continue
                        try:
                            task = build_task(row)
                        except Exception as exc:
                            error_counts[type(exc).__name__] += 1
                            if len(first_errors) < 10:
                                first_errors.append(
                                    {
                                        "row_id": row_id,
                                        "location": str(row.get("location", "")),
                                        "resolved_midi_path": str(resolve_midi_path(str(row.get("location", "")), midi_root)),
                                        "error": f"{type(exc).__name__}: {exc}",
                                    }
                                )
                            err += 1
                            out.write(
                                json.dumps(
                                    {
                                        "row_id": row_id,
                                        "location": row.get("location", ""),
                                        "status": "error",
                                        "error": f"{type(exc).__name__}: {exc}",
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            pbar.update(1)
                            continue

                        fut = pool.submit(prepare_midi_excerpts_task, task)
                        pending[fut] = task

                        if len(pending) >= max_inflight:
                            done_fut = next(as_completed(pending))
                            done_task = pending.pop(done_fut)
                            try:
                                done_result = done_fut.result()
                            except Exception as exc:
                                done_result = {
                                    "status": "error",
                                    "error_type": type(exc).__name__,
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "resolved_midi_path": str(resolve_midi_path(str(done_task.get("location", "")), midi_root)),
                                    "excerpts": [],
                                }
                            write_result(done_task, done_result)
                            pbar.update(1)

                    while pending:
                        done_fut = next(as_completed(pending))
                        done_task = pending.pop(done_fut)
                        try:
                            done_result = done_fut.result()
                        except Exception as exc:
                            done_result = {
                                "status": "error",
                                "error_type": type(exc).__name__,
                                "error": f"{type(exc).__name__}: {exc}",
                                "resolved_midi_path": str(resolve_midi_path(str(done_task.get("location", "")), midi_root)),
                                "excerpts": [],
                            }
                        write_result(done_task, done_result)
                        pbar.update(1)
            finally:
                pbar.close()

        def write_result(task: dict[str, Any], result: dict[str, Any]) -> None:
            nonlocal ok, err, skipped, first_ok_preview
            row_id = str(task["row_id"])
            record: dict[str, Any] = {
                "row_id": row_id,
                "location": task.get("location", ""),
                "status": "ok",
                "error": "",
            }
            if result.get("status") != "ok":
                record["status"] = "error"
                record["error"] = str(result.get("error", ""))
                error_type = str(result.get("error_type", "Exception"))
                error_counts[error_type] += 1
                if len(first_errors) < 10:
                    first_errors.append(
                        {
                            "row_id": row_id,
                            "location": str(task.get("location", "")),
                            "resolved_midi_path": str(result.get("resolved_midi_path", "")),
                            "error": record["error"],
                        }
                    )
                err += 1
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                return

            for k, v in dict(result.get("align_stats", {})).items():
                align_aggregate[k] += int(v)

            original_midi_len_raw = int(result.get("original_midi_len_raw", result["original_midi_len"]))
            original_midi_len = int(result["original_midi_len"])
            for excerpt in result["excerpts"]:
                midi_events = excerpt["events"]
                if not midi_events or (len(midi_events) % 3 != 0):
                    skipped += 1
                    continue
                example_id = row_id if args.excerpt_mode == "truncate" else f"{row_id}_ex{int(excerpt['excerpt_idx']):03d}"
                if example_id in done:
                    skipped += 1
                    continue
                item = dict(record)
                item.update(
                    {
                        "example_id": example_id,
                        "source_row_id": row_id,
                        "excerpt_mode": args.excerpt_mode,
                        "excerpt_idx": int(excerpt["excerpt_idx"]),
                        "excerpt_start": int(excerpt["excerpt_start"]),
                        "excerpt_end": int(excerpt["excerpt_end"]),
                        "original_midi_len_raw": original_midi_len_raw,
                        "original_midi_len": original_midi_len,
                        "text": task["text"],
                        "text_input_ids": task["text_input_ids"],
                        "midi_event_ids": midi_events,
                        "midi_token_ids": [int(x + LLAMA_VOCAB_SIZE) for x in midi_events],
                        "midi_bos_token_id": int(AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE),
                        "skill": task["skill"],
                        "midi_path": str(result["midi_path"]),
                        "text_len": int(len(task["text_input_ids"])),
                        "midi_len": int(len(midi_events)),
                    }
                )
                ok += 1
                if first_ok_preview is None:
                    first_ok_preview = {
                        "example_id": example_id,
                        "row_id": row_id,
                        "text": task["text"],
                        "text_len": int(len(task["text_input_ids"])),
                        "skill_dim": int(len(task["skill"])),
                        "skill_head": task["skill"][:8],
                        "midi_len": int(len(midi_events)),
                        "original_midi_len_raw": original_midi_len_raw,
                        "original_midi_len": original_midi_len,
                        "excerpt_start": int(excerpt["excerpt_start"]),
                        "excerpt_end": int(excerpt["excerpt_end"]),
                    }

                # token role profiling for debugging non T/D/N events
                for pos, e in enumerate(midi_events):
                    role = classify_event(int(e), pos % 3)
                    token_role_counts[role] += 1
                    if role.startswith("other_"):
                        non_tdn_position_counts[f"{role}@{pos % 3}"] += 1
                        if len(non_tdn_token_examples) < 20:
                            non_tdn_token_examples.append(
                                {
                                    "example_id": example_id,
                                    "event_index": int(pos),
                                    "event_id": int(e),
                                    "role": role,
                                }
                            )
                out.write(json.dumps(item, ensure_ascii=False) + "\n")


    split_report = {}
    if args.write_split:
        split_report = write_train_val_split(
            out_jsonl=out_jsonl,
            out_dir=out_dir,
            val_mid_count=int(args.val_mid_count),
            val_target_examples=int(args.val_target_examples),
            split_seed=int(args.split_seed),
        )
    report = {
        "table": str(table_path),
        "midi_root": str(midi_root),
        "out_jsonl": str(out_jsonl),
        "rows_requested": int(len(df)),
        "ok_this_run": int(ok),
        "error_this_run": int(err),
        "skipped_existing": int(skipped),
        "skill_dim": int(len(skills)),
        "model": args.model,
        "text_mode": args.text_mode,
        "max_text_tokens": int(args.max_text_tokens),
        "max_midi_tokens": int(args.max_midi_tokens),
        "excerpt_mode": args.excerpt_mode,
        "num_excerpts": int(args.num_excerpts),
        "workers": int(args.workers),
        "write_split": bool(args.write_split),
        "val_mid_count": int(args.val_mid_count),
        "val_target_examples": int(args.val_target_examples),
        "split_seed": int(args.split_seed),
        "llama_vocab_size": LLAMA_VOCAB_SIZE,
        "midi_event_vocab_size": int(MIDI_EVENT_VOCAB_SIZE),
        "midi_bos_token_id": int(AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE),
        "alignment_stats": dict(align_aggregate),
        "token_role_counts": dict(token_role_counts),
        "non_tdn_position_counts": dict(non_tdn_position_counts),
        "non_tdn_token_examples": non_tdn_token_examples,
        "split_report": split_report,
        "error_counts": dict(error_counts),
        "first_errors": first_errors,
        "first_ok_preview": first_ok_preview,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
