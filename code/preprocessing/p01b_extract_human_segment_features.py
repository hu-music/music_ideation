from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi

from midi_feature_extractor.common import get_beats
from midi_feature_extractor.io import collect_notes, load_pretty_midi
from midi_feature_extractor.utils import EPS, repeated_ngram_rate, slope_over_index


BASE_SEGMENT_METRICS = [
    "note_density",
    "onset_density",
    "drum_density",
    "polyphony",
    "pitch_mean",
    "pitch_std",
    "pitch_range",
    "velocity_mean",
    "register_range",
    "active_track_count",
    "topline_mean_pitch",
    "topline_pitch_range",
    "pitch_repetition_rate",
    "rhythm_repetition_rate",
]

AGGREGATIONS = ["mean", "std", "min", "max", "slope"]

SEGMENT_FEATURE_COLS = [
    "seg__num_segments",
    "seg__beat_window",
    "seg__hop_beats",
]
for metric in BASE_SEGMENT_METRICS:
    for agg in AGGREGATIONS:
        SEGMENT_FEATURE_COLS.append(f"seg__{metric}_{agg}")
SEGMENT_FEATURE_COLS.extend(
    [
        "seg__texture_change_rate",
        "seg__pitch_activity_ratio",
        "seg__drum_activity_ratio",
    ]
)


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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def _duration_entropy_values(values: list[float], step: float = 0.25) -> list[float]:
    if not values:
        return []
    return [round(v / step) * step for v in values]


def _time_weighted_polyphony(notes, start: float, end: float) -> float:
    events: list[tuple[float, int]] = []
    for n in notes:
        if n.end <= start or n.start >= end:
            continue
        s = max(float(n.start), start)
        e = min(float(n.end), end)
        if e <= s:
            continue
        events.append((s, 1))
        events.append((e, -1))
    if not events:
        return 0.0
    events.sort(key=lambda x: (x[0], -x[1]))
    active = 0
    last = start
    area = 0.0
    for t, delta in events:
        t = min(max(t, start), end)
        if t > last:
            area += active * (t - last)
            last = t
        active += delta
    if end > last:
        area += active * (end - last)
    return float(area / max(end - start, EPS))


def _topline_pitches(notes) -> list[int]:
    by_onset: dict[float, int] = {}
    for n in notes:
        onset = round(float(n.start), 4)
        by_onset[onset] = max(by_onset.get(onset, -1), int(n.pitch))
    return [p for _, p in sorted(by_onset.items())]


def _segment_windows(pm, beat_window: float, hop_beats: float) -> list[tuple[float, float]]:
    duration = float(pm.get_end_time())
    if duration <= 0:
        return []
    beats = np.asarray(get_beats(pm), dtype=float)
    if len(beats) >= 2:
        beat_len = float(np.median(np.diff(beats)))
        if beat_len <= EPS:
            beat_len = 0.5
        start = float(beats[0])
    else:
        beat_len = 0.5
        start = 0.0
    window_sec = max(float(beat_window) * beat_len, EPS)
    hop_sec = max(float(hop_beats) * beat_len, EPS)
    windows: list[tuple[float, float]] = []
    t = start
    while t < duration:
        e = min(t + window_sec, duration)
        if e - t >= 0.5 * window_sec or not windows:
            windows.append((float(t), float(e)))
        t += hop_sec
    return windows


def _segment_metrics(pm, beat_window: float, hop_beats: float) -> dict[str, float]:
    pitched = collect_notes(pm, include_drums=False)
    drums = collect_notes(pm, include_drums=True, drums_only=True)
    windows = _segment_windows(pm, beat_window, hop_beats)
    values = {metric: [] for metric in BASE_SEGMENT_METRICS}

    for start, end in windows:
        dur = max(end - start, EPS)
        seg_pitched = [n for n in pitched if start <= n.start < end]
        seg_drums = [n for n in drums if start <= n.start < end]
        pitches = [int(n.pitch) for n in seg_pitched]
        velocities = [int(n.velocity) for n in seg_pitched]
        onsets = sorted(set(round(float(n.start), 4) for n in seg_pitched))
        tracks = {int(n.instrument_index) for n in seg_pitched}
        topline = _topline_pitches(seg_pitched)
        durations = _duration_entropy_values([float(n.duration) for n in seg_pitched])

        values["note_density"].append(float(len(seg_pitched) / dur))
        values["onset_density"].append(float(len(onsets) / dur))
        values["drum_density"].append(float(len(seg_drums) / dur))
        values["polyphony"].append(_time_weighted_polyphony(pitched, start, end))
        values["pitch_mean"].append(float(np.mean(pitches)) if pitches else 0.0)
        values["pitch_std"].append(float(np.std(pitches)) if len(pitches) > 1 else 0.0)
        values["pitch_range"].append(float(max(pitches) - min(pitches)) if pitches else 0.0)
        values["velocity_mean"].append(float(np.mean(velocities)) if velocities else 0.0)
        values["register_range"].append(float(max(pitches) - min(pitches)) if pitches else 0.0)
        values["active_track_count"].append(float(len(tracks)))
        values["topline_mean_pitch"].append(float(np.mean(topline)) if topline else 0.0)
        values["topline_pitch_range"].append(float(max(topline) - min(topline)) if topline else 0.0)
        values["pitch_repetition_rate"].append(repeated_ngram_rate(topline, n=4))
        values["rhythm_repetition_rate"].append(repeated_ngram_rate(durations, n=4))

    out: dict[str, float] = {
        "seg__num_segments": float(len(windows)),
        "seg__beat_window": float(beat_window),
        "seg__hop_beats": float(hop_beats),
    }
    for metric, seq in values.items():
        arr = np.asarray(seq, dtype=float)
        if len(arr) == 0:
            arr = np.asarray([0.0], dtype=float)
        out[f"seg__{metric}_mean"] = float(np.mean(arr))
        out[f"seg__{metric}_std"] = float(np.std(arr))
        out[f"seg__{metric}_min"] = float(np.min(arr))
        out[f"seg__{metric}_max"] = float(np.max(arr))
        out[f"seg__{metric}_slope"] = slope_over_index(arr)

    poly = np.asarray(values["polyphony"], dtype=float)
    pitch_density = np.asarray(values["note_density"], dtype=float)
    drum_density = np.asarray(values["drum_density"], dtype=float)
    out["seg__texture_change_rate"] = float(np.mean(np.abs(np.diff(poly)))) if len(poly) > 1 else 0.0
    out["seg__pitch_activity_ratio"] = float(np.mean(pitch_density > 0)) if len(pitch_density) else 0.0
    out["seg__drum_activity_ratio"] = float(np.mean(drum_density > 0)) if len(drum_density) else 0.0
    return out


def extract_one(args):
    row, midi_root, beat_window, hop_beats = args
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
        "midi_path": midi_path,
        "status": "ok",
        "error": "",
        "elapsed_sec": 0.0,
    }
    t0 = time.time()
    try:
        if not os.path.exists(midi_path):
            raise FileNotFoundError(midi_path)
        pm = load_pretty_midi(midi_path)
        base.update(_segment_metrics(pm, beat_window, hop_beats))
    except Exception as exc:
        base["status"] = "error"
        base["error"] = f"{type(exc).__name__}: {exc}"
        for col in SEGMENT_FEATURE_COLS:
            base[col] = 0.0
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
        description="Fast fixed-beat-window MIDI segment feature extraction from train.json JSONL."
    )
    parser.add_argument("--jsonl", default="../train.json", help="Path to train.json JSONL.")
    parser.add_argument(
        "--midi-root",
        default="../../data",
        help="Root prepended to each row['location'].",
    )
    parser.add_argument("--out-dir", default="outputs/p01_human_segment_features", help="Output directory.")
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None, help="Optional debug limit.")
    parser.add_argument("--include-test", action="store_true", help="Include test_set=true rows.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--beat-window", type=float, default=8.0)
    parser.add_argument("--hop-beats", type=float, default=8.0)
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
        "midi_path",
        "status",
        "error",
        "elapsed_sec",
    ]
    fieldnames = meta_cols + SEGMENT_FEATURE_COLS

    rows = []
    for row in iter_jsonl(jsonl):
        if (not args.include_test) and bool(row.get("test_set", False)):
            continue
        rows.append(row)
        if args.limit is not None and len(rows) >= args.limit:
            break

    manifest_path = out_dir / "segment_feature_names.json"
    manifest_path.write_text(
        json.dumps(
            {
                "meta_cols": meta_cols,
                "segment_feature_cols": SEGMENT_FEATURE_COLS,
                "fieldnames": fieldnames,
                "beat_window": args.beat_window,
                "hop_beats": args.hop_beats,
                "segmentation": "fixed beat windows from PrettyMIDI beat grid; not claimed as strict bar-level analysis",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"jsonl={jsonl}")
    print(f"midi_root={midi_root}")
    print(f"out_dir={out_dir}")
    print(f"rows={len(rows)} workers={args.workers} shard_size={args.shard_size}")
    print(f"segment_features={len(SEGMENT_FEATURE_COLS)} beat_window={args.beat_window} hop_beats={args.hop_beats}")

    t_all = time.time()
    for shard_idx, shard in chunked(rows, args.shard_size):
        out_path = out_dir / f"features_segment_{shard_idx:05d}.csv"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] shard {shard_idx:05d} exists: {out_path.name}")
            continue
        print(f"[run ] shard {shard_idx:05d} n={len(shard)}")
        tasks = [(row, midi_root, args.beat_window, args.hop_beats) for row in shard]
        done: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(extract_one, task) for task in tasks]
            for k, fut in enumerate(as_completed(futures), 1):
                done.append(fut.result())
                if k % 100 == 0 or k == len(futures):
                    ok = sum(1 for r in done if r["status"] == "ok")
                    print(f"  progress {k}/{len(futures)} ok={ok} err={len(done)-ok}")
        done.sort(key=lambda r: int(r["row_id"]) if str(r["row_id"]).isdigit() else 10**18)
        audit = quick_audit_rows(done, SEGMENT_FEATURE_COLS)
        write_rows(out_path, done, fieldnames)
        ok = sum(1 for r in done if r["status"] == "ok")
        print(
            f"[done] shard {shard_idx:05d} ok={ok} err={len(done)-ok} "
            f"fix_nonnum={audit['non_numeric_fixes']} fix_nonfinite={audit['non_finite_fixes']} -> {out_path.name}"
        )

    print(f"finished in {(time.time() - t_all) / 60:.2f} min")


if __name__ == "__main__":
    main()
