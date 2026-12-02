from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from midi_feature_extractor.extractor import (
    DEFAULT_EXCLUDED_NUMERIC_KEYS,
    feature_extraction,
)
from midi_feature_extractor.schema import FEATURE_SPECS


MUSIC21_DEPENDENT_CATEGORIES = {"tonality", "harmony"}

METADATA_FEATURE_COLS = [
    "meta__tempo_bpm",
    "meta__duration_sec",
    "meta__time_signature_numerator",
    "meta__time_signature_denominator",
    "meta__key_is_major",
    "meta__key_is_minor",
    "meta__genre_count",
    "meta__mood_count",
    "meta__instrument_count",
    "meta__chord_summary_count",
    "meta__chord_summary_unique",
    "meta__chord_summary_entropy",
    "meta__all_chords_count",
    "meta__all_chords_unique",
    "meta__all_chords_entropy",
    "meta__all_chords_diversity",
    "meta__all_chords_change_rate",
    "meta__all_chords_per_second",
]


def default_numeric_feature_names(include_length_dependent: bool = False) -> list[str]:
    names: list[str] = []
    for spec in FEATURE_SPECS:
        if spec.dtype not in {"continuous", "count", "binary"}:
            continue
        key = f"{spec.category}__{spec.name}"
        if (not include_length_dependent) and key in DEFAULT_EXCLUDED_NUMERIC_KEYS:
            continue
        names.append(key)
    return names


def fast_safe_numeric_feature_names(
    include_length_dependent: bool = False,
    include_music21_dependent: bool = False,
) -> list[str]:
    names: list[str] = []
    for spec in FEATURE_SPECS:
        if (not include_music21_dependent) and spec.category in MUSIC21_DEPENDENT_CATEGORIES:
            continue
        if spec.dtype not in {"continuous", "count", "binary"}:
            continue
        key = f"{spec.category}__{spec.name}"
        if (not include_length_dependent) and key in DEFAULT_EXCLUDED_NUMERIC_KEYS:
            continue
        names.append(key)
    return names


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_row_id"] = idx
            yield row


def chunked(items: list[dict[str, Any]], size: int):
    for i in range(0, len(items), size):
        yield i // size, items[i : i + size]


def resolve_midi_path(midi_root: str, location: str) -> str:
    loc = Path(location)
    if loc.is_absolute():
        return str(loc)
    return str(Path(midi_root) / loc)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _entropy_from_counts(counts: list[float]) -> float:
    total = sum(c for c in counts if c > 0)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def _parse_time_signature(value: Any) -> tuple[float, float]:
    if not isinstance(value, str) or "/" not in value:
        return 0.0, 0.0
    left, right = value.split("/", 1)
    return _as_float(left), _as_float(right)


def metadata_numeric_features(row: dict[str, Any]) -> dict[str, float]:
    """Low-dispute numeric descriptors derived from train.json metadata.

    These are intentionally kept separate from MIDI-extracted features. Chord
    columns here are metadata-level descriptors, not music21 harmonic analysis.
    """
    duration = _as_float(row.get("duration"))
    ts_num, ts_den = _parse_time_signature(row.get("time_signature"))
    key = str(row.get("key") or "").lower()

    chord_summary = [str(x) for x in _as_list(row.get("chord_summary")) if str(x)]
    chord_summary_counts = [
        _as_float(x) for x in _as_list(row.get("chord_summary_occurence"))
    ]
    if (not chord_summary_counts or sum(chord_summary_counts) <= 0) and chord_summary:
        chord_summary_counts = list(Counter(chord_summary).values())

    all_chords = [str(x) for x in _as_list(row.get("all_chords")) if str(x)]
    all_chord_counts = list(Counter(all_chords).values())
    chord_changes = sum(
        1 for a, b in zip(all_chords, all_chords[1:]) if a != b
    )
    all_chords_count = len(all_chords)

    return {
        "meta__tempo_bpm": _as_float(row.get("tempo")),
        "meta__duration_sec": duration,
        "meta__time_signature_numerator": ts_num,
        "meta__time_signature_denominator": ts_den,
        "meta__key_is_major": 1.0 if "major" in key else 0.0,
        "meta__key_is_minor": 1.0 if "minor" in key else 0.0,
        "meta__genre_count": float(len(_as_list(row.get("genre")))),
        "meta__mood_count": float(len(_as_list(row.get("mood")))),
        "meta__instrument_count": float(len(_as_list(row.get("instrument_summary")))),
        "meta__chord_summary_count": float(len(chord_summary)),
        "meta__chord_summary_unique": float(len(set(chord_summary))),
        "meta__chord_summary_entropy": _entropy_from_counts(chord_summary_counts),
        "meta__all_chords_count": float(all_chords_count),
        "meta__all_chords_unique": float(len(set(all_chords))),
        "meta__all_chords_entropy": _entropy_from_counts(all_chord_counts),
        "meta__all_chords_diversity": (
            float(len(set(all_chords))) / all_chords_count
            if all_chords_count
            else 0.0
        ),
        "meta__all_chords_change_rate": (
            float(chord_changes) / max(all_chords_count - 1, 1)
            if all_chords_count
            else 0.0
        ),
        "meta__all_chords_per_second": (
            float(all_chords_count) / duration if duration > 0 else 0.0
        ),
    }


def extract_one(args):
    row, midi_root, include_length_dependent, selected_feature_names = args
    selected_feature_names = set(selected_feature_names)
    location = row.get("location", "")
    midi_path = resolve_midi_path(midi_root, location)
    base = {
        "row_id": row.get("_row_id", ""),
        "location": location,
        "caption": row.get("caption", ""),
        "test_set": row.get("test_set", ""),
        "key": row.get("key", ""),
        "time_signature": row.get("time_signature", ""),
        "tempo": row.get("tempo", ""),
        "duration": row.get("duration", ""),
        "genre": "|".join(row.get("genre", []) or []),
        "mood": "|".join(row.get("mood", []) or []),
        "instrument_summary": "|".join(row.get("instrument_summary", []) or []),
        "chord_summary": "|".join(row.get("chord_summary", []) or []),
        "midi_path": midi_path,
        "status": "ok",
        "error": "",
        "elapsed_sec": 0.0,
    }
    base.update(metadata_numeric_features(row))
    t0 = time.time()
    try:
        if not os.path.exists(midi_path):
            raise FileNotFoundError(midi_path)
        res = feature_extraction(
            midi_path,
            return_dataframe=False,
            parse_music21=False,
            include_length_dependent=include_length_dependent,
        )
        for name, value in zip(res["numeric_feature_names"], res["numeric_vector"]):
            if name in selected_feature_names:
                base[name] = value
    except Exception as exc:
        base["status"] = "error"
        base["error"] = f"{type(exc).__name__}: {exc}"
    base["elapsed_sec"] = round(time.time() - t0, 4)
    return base


def write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def quick_audit_rows(rows: list[dict[str, Any]], numeric_cols: list[str]) -> dict[str, Any]:
    non_numeric = 0
    non_finite = 0
    for row in rows:
        for c in numeric_cols:
            v = row.get(c, 0.0)
            try:
                fv = float(v)
            except Exception:
                non_numeric += 1
                row[c] = 0.0
                continue
            if math.isnan(fv) or math.isinf(fv):
                non_finite += 1
                row[c] = 0.0
            else:
                row[c] = fv
    return {
        "rows": int(len(rows)),
        "non_numeric_fixes": int(non_numeric),
        "non_finite_fixes": int(non_finite),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Fast batch MIDI feature extraction from train.json JSONL."
    )
    parser.add_argument("--jsonl", default="../train.json", help="Path to train.json JSONL.")
    parser.add_argument(
        "--midi-root",
        default="../../data",
        help="Root prepended to each row['location'], e.g. ../data from repo root.",
    )
    parser.add_argument("--out-dir", default="outputs/p01_human_piece_features", help="Output directory.")
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None, help="Optional debug limit.")
    parser.add_argument("--include-test", action="store_true", help="Include test_set=true rows.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--include-length-dependent", action="store_true")
    parser.add_argument(
        "--include-music21-dependent-fast",
        action="store_true",
        help=(
            "Include tonality/harmony columns even though parse_music21=False. "
            "By default these are excluded because they are conservative defaults, not real analysis."
        ),
    )
    args = parser.parse_args()

    jsonl = Path(args.jsonl).resolve()
    midi_root = str(Path(args.midi_root).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_cols = [
        "row_id",
        "location",
        "caption",
        "test_set",
        "key",
        "time_signature",
        "tempo",
        "duration",
        "genre",
        "mood",
        "instrument_summary",
        "chord_summary",
        "midi_path",
        "status",
        "error",
        "elapsed_sec",
    ]
    feature_cols = fast_safe_numeric_feature_names(
        include_length_dependent=args.include_length_dependent,
        include_music21_dependent=args.include_music21_dependent_fast,
    )
    fieldnames = meta_cols + METADATA_FEATURE_COLS + feature_cols

    rows = []
    for row in iter_jsonl(jsonl):
        if (not args.include_test) and bool(row.get("test_set", False)):
            continue
        rows.append(row)
        if args.limit is not None and len(rows) >= args.limit:
            break

    print(f"jsonl={jsonl}")
    print(f"midi_root={midi_root}")
    print(f"out_dir={out_dir}")
    print(f"rows={len(rows)} workers={args.workers} shard_size={args.shard_size}")
    print(f"features={len(feature_cols)} parse_music21=False")

    manifest_path = out_dir / "feature_names.json"
    manifest_path.write_text(
        json.dumps(
            {
                "meta_cols": meta_cols,
                "metadata_feature_cols": METADATA_FEATURE_COLS,
                "feature_cols": feature_cols,
                "fieldnames": fieldnames,
                "parse_music21": False,
                "include_length_dependent": args.include_length_dependent,
                "excluded_fast_categories": []
                if args.include_music21_dependent_fast
                else sorted(MUSIC21_DEPENDENT_CATEGORIES),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    t_all = time.time()
    for shard_idx, shard in chunked(rows, args.shard_size):
        out_path = out_dir / f"features_fast_{shard_idx:05d}.csv"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] shard {shard_idx:05d} exists: {out_path.name}")
            continue
        print(f"[run ] shard {shard_idx:05d} n={len(shard)}")
        tasks = [
            (row, midi_root, args.include_length_dependent, feature_cols)
            for row in shard
        ]
        done: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(extract_one, task) for task in tasks]
            for k, fut in enumerate(as_completed(futures), 1):
                done.append(fut.result())
                if k % 100 == 0 or k == len(futures):
                    ok = sum(1 for r in done if r["status"] == "ok")
                    print(f"  progress {k}/{len(futures)} ok={ok} err={len(done)-ok}")
        done.sort(key=lambda r: int(r["row_id"]) if str(r["row_id"]).isdigit() else 10**18)
        audit = quick_audit_rows(done, METADATA_FEATURE_COLS + feature_cols)
        write_rows(out_path, done, fieldnames)
        ok = sum(1 for r in done if r["status"] == "ok")
        print(
            f"[done] shard {shard_idx:05d} ok={ok} err={len(done)-ok} "
            f"fix_nonnum={audit['non_numeric_fixes']} fix_nonfinite={audit['non_finite_fixes']} -> {out_path.name}"
        )

    print(f"finished in {(time.time() - t_all) / 60:.2f} min")


if __name__ == "__main__":
    main()
