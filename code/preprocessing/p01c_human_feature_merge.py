from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_SCHEMA = Path(__file__).with_name("feature_schema_159.json")


def read_shards(directory: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards matched {directory / pattern}")
    frames = []
    for path in paths:
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    return df


def fixed_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = json.loads(FEATURE_SCHEMA.read_text(encoding="utf-8"))
    if len(feature_cols) != 159 or len(set(feature_cols)) != 159:
        raise ValueError(f"Expected 159 unique feature names in {FEATURE_SCHEMA}")
    if df.empty:
        raise ValueError("No successful pieces matched between the two feature inputs")
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required MIDI features: {', '.join(missing)}")
    x = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    invalid = x.columns[x.isna().all()].tolist()
    if invalid:
        raise ValueError(f"Required MIDI features have no finite numeric values: {', '.join(invalid)}")
    return x.fillna(x.median())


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
        help="Backward compatibility: the fixed paper schema already excludes metadata features.",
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

    x = fixed_feature_matrix(merged)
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
        "feature_schema": FEATURE_SCHEMA.name,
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
