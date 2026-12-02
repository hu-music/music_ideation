from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_EXCLUDE_EXACT = {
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
    "meta__duration_sec",
    "meta__all_chords_count",
    "meta__chord_summary_count",
    "meta__chord_summary_entropy",
    "seg__num_segments",
    "seg__beat_window",
    "seg__hop_beats",
}

DEFAULT_EXCLUDE_PREFIXES = (
    "global__duration_sec",
    "global__num_tracks_",
    "global__num_notes_",
)


def read_shards(directory: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards matched {directory / pattern}")
    frames = []
    for path in paths:
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    return df


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for col in df.columns:
        if col in DEFAULT_EXCLUDE_EXACT:
            continue
        if any(col.startswith(prefix) for prefix in DEFAULT_EXCLUDE_PREFIXES):
            continue
        if col.endswith("_seg"):
            continue
        if col.endswith("_piece"):
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().mean() < 0.95:
            continue
        cols.append(col)
    return cols


def clean_numeric_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    x = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    all_nan = x.columns[x.notna().sum(axis=0) == 0].tolist()
    if all_nan:
        x = x.drop(columns=all_nan)
    x = x.fillna(x.median(numeric_only=True)).fillna(0.0)
    constant_cols = [c for c in x.columns if x[c].nunique(dropna=False) <= 1]
    if constant_cols:
        x = x.drop(columns=constant_cols)
    return x


def main():
    parser = argparse.ArgumentParser(
        description="Merge piece-level and segment-level shards into a path-feature table."
    )
    parser.add_argument("--stage1-dir", default="outputs/p01_human_piece_features")
    parser.add_argument("--segment-dir", default="outputs/p01_human_segment_features")
    parser.add_argument("--out-dir", default="outputs/p02_path_features_with_meta")
    parser.add_argument("--piece-pattern", default="features_fast_*.csv")
    parser.add_argument("--segment-pattern", default="features_segment_*.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--exclude-meta-features",
        action="store_true",
        help="Exclude meta__ columns so the feature space only uses descriptors computable for generated MIDI.",
    )
    args = parser.parse_args()

    stage1_dir = Path(args.stage1_dir).resolve()
    segment_dir = Path(args.segment_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"stage1_dir={stage1_dir}")
    print(f"segment_dir={segment_dir}")
    print(f"out_dir={out_dir}")

    piece = read_shards(stage1_dir, args.piece_pattern)
    segment = read_shards(segment_dir, args.segment_pattern)
    print(f"piece rows={len(piece)} cols={len(piece.columns)}")
    print(f"segment rows={len(segment)} cols={len(segment.columns)}")

    piece = piece[piece["status"].astype(str) == "ok"].copy()
    segment = segment[segment["status"].astype(str) == "ok"].copy()
    if args.max_rows is not None:
        piece = piece.head(args.max_rows)
        segment = segment.head(args.max_rows)

    id_cols = ["row_id", "location"]
    keep_piece = [c for c in piece.columns if c not in {"caption", "midi_path", "error", "elapsed_sec"}]
    keep_segment = [
        c
        for c in segment.columns
        if c in id_cols or c.startswith("seg__")
    ]
    merged = piece[keep_piece].merge(
        segment[keep_segment],
        on=id_cols,
        how="inner",
        validate="one_to_one",
    )
    print(f"merged rows={len(merged)} cols={len(merged.columns)}")

    feature_cols = numeric_feature_columns(merged)
    if args.exclude_meta_features:
        feature_cols = [c for c in feature_cols if not c.startswith("meta__")]
    x = clean_numeric_matrix(merged, feature_cols)
    feature_cols = list(x.columns)

    ids = merged[id_cols + [c for c in ["caption", "key", "time_signature", "tempo", "duration"] if c in merged.columns]]
    ids.to_csv(out_dir / "path_feature_ids.csv", index=False)
    x.to_csv(out_dir / "path_feature_matrix.csv", index=False)
    merged.to_csv(out_dir / "path_features_merged.csv", index=False)

    report = {
        "piece_rows_ok": int(len(piece)),
        "segment_rows_ok": int(len(segment)),
        "merged_rows": int(len(merged)),
        "merged_cols": int(len(merged.columns)),
        "model_feature_count": int(len(feature_cols)),
        "feature_cols": feature_cols,
        "exclude_meta_features": bool(args.exclude_meta_features),
        "excluded_exact": sorted(DEFAULT_EXCLUDE_EXACT),
        "excluded_prefixes": list(DEFAULT_EXCLUDE_PREFIXES),
    }
    (out_dir / "path_feature_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"model features={len(feature_cols)}")
    print(f"wrote {out_dir / 'path_feature_matrix.csv'}")
    print(f"wrote {out_dir / 'path_feature_ids.csv'}")
    print(f"wrote {out_dir / 'path_feature_report.json'}")


if __name__ == "__main__":
    main()
