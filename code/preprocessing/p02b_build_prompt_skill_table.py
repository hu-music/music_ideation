from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


MOOD_BUCKETS = {
    "film": "cinematic",
    "movie": "cinematic",
    "cinematic": "cinematic",
    "epic": "epic",
    "dramatic": "dramatic",
    "melodic": "melodic",
    "happy": "happy",
    "sad": "sad",
    "relaxing": "relaxing",
    "calm": "calm",
    "peaceful": "calm",
    "energetic": "energetic",
    "dark": "dark",
    "romantic": "romantic",
    "space": "spacious",
    "spacious": "spacious",
    "dream": "dreamy",
    "dreamy": "dreamy",
    "uplifting": "uplifting",
    "suspense": "suspenseful",
    "suspenseful": "suspenseful",
    "groovy": "groovy",
    "funky": "groovy",
}

GENRE_BUCKETS = {
    "electronic": "electronic",
    "classical": "classical",
    "pop": "pop",
    "rock": "rock",
    "jazz": "jazz",
    "folk": "folk",
    "country": "country",
    "hip hop": "hip hop",
    "hip-hop": "hip hop",
    "rap": "hip hop",
    "dance": "dance",
    "edm": "dance",
    "ambient": "ambient",
    "soundtrack": "soundtrack",
    "orchestral": "orchestral",
    "r&b": "r&b",
    "blues": "blues",
    "latin": "latin",
    "reggae": "reggae",
    "metal": "metal",
}

OUTPUT_BASE_COLS = [
    "row_id",
    "location",
    "caption",
    "C_general_intent",
    "C_bucket_seed",
    "R_hard_constraints",
    "R_soft_constraints",
    "I_instrumentation",
    "U_residual_instruction",
    "genre",
    "mood",
    "key",
    "time_signature",
    "tempo",
    "tempo_word",
    "duration",
    "duration_word",
    "chord_summary",
    "test_set",
]


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["row_id"] = str(idx)
            yield row


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def clean_text(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def clean_list(value: Any, max_items: int | None = None) -> list[str]:
    items = []
    for x in _as_list(value):
        text = clean_text(x)
        if text:
            items.append(text)
    if max_items is not None:
        items = items[:max_items]
    return items


def top_weighted_items(items: Any, probs: Any, top_k: int, min_prob: float = 0.0) -> list[str]:
    names = clean_list(items)
    weights = _as_list(probs)
    pairs = []
    for idx, name in enumerate(names):
        try:
            weight = float(weights[idx]) if idx < len(weights) else 1.0
        except Exception:
            weight = 1.0
        if weight >= min_prob:
            pairs.append((name, weight))
    if not pairs:
        pairs = [(name, 1.0) for name in names]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [name for name, _ in pairs[:top_k]]


def normalize_bucket_item(text: str, mapping: dict[str, str]) -> str:
    low = text.lower().strip()
    if low in mapping:
        return mapping[low]
    for key, value in mapping.items():
        if key in low:
            return value
    return low.replace("_", "-")


def uniq_keep_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        norm = item.strip()
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            out.append(norm)
    return out


def pipe_join(items: list[str]) -> str:
    return "|".join(uniq_keep_order(items))


def build_decomposition(row: dict[str, Any], top_genres: int, top_moods: int, top_instruments: int, top_chords: int) -> dict[str, Any]:
    genres = top_weighted_items(row.get("genre"), row.get("genre_prob"), top_genres)
    moods = top_weighted_items(row.get("mood"), row.get("mood_prob"), top_moods)
    instruments = clean_list(row.get("instrument_summary"), top_instruments)
    chords = clean_list(row.get("chord_summary"), top_chords)

    genre_bucket_items = uniq_keep_order([normalize_bucket_item(x, GENRE_BUCKETS) for x in genres])
    mood_bucket_items = uniq_keep_order([normalize_bucket_item(x, MOOD_BUCKETS) for x in moods])

    # C is intentionally broad: genre/style family plus a few mood words, never key/meter/tempo/instrument list.
    c_parts = []
    if mood_bucket_items:
        c_parts.extend(mood_bucket_items[:2])
    if genre_bucket_items:
        c_parts.extend(genre_bucket_items[:2])
    c_general = " ".join(uniq_keep_order(c_parts)).strip()
    if c_general:
        c_general = f"{c_general} piece"
    else:
        c_general = "general symbolic music piece"

    bucket_parts = []
    if mood_bucket_items:
        bucket_parts.append(mood_bucket_items[0])
    if genre_bucket_items:
        bucket_parts.append(genre_bucket_items[0])
    c_bucket = " ".join(uniq_keep_order(bucket_parts)).strip() or "general music"

    hard = []
    for key in ["key", "time_signature", "tempo_word", "duration_word"]:
        value = clean_text(row.get(key))
        if value:
            hard.append(value)
    soft = []
    tempo = row.get("tempo")
    if tempo not in [None, ""]:
        try:
            tempo_int = int(float(tempo))
            soft.append(f"{tempo_int} BPM")
        except Exception:
            pass
    soft.extend(genres)
    soft.extend(moods)
    if chords:
        soft.append("chord summary: " + ", ".join(chords))

    residual_terms = []
    # Keep U as atmosphere/narrative residual. Since MidiCaps captions are mostly metadata verbalizations,
    # this deterministic version uses mood words that are not already in the coarse bucket as residual nuance.
    for mood in moods:
        mapped = normalize_bucket_item(mood, MOOD_BUCKETS)
        if mapped not in mood_bucket_items[:2]:
            residual_terms.append(mapped)
    if residual_terms:
        residual = ", ".join(uniq_keep_order(residual_terms)) + " atmosphere"
    elif mood_bucket_items:
        residual = ", ".join(mood_bucket_items[:2]) + " atmosphere"
    else:
        residual = ""

    return {
        "row_id": str(row.get("row_id", "")),
        "location": clean_text(row.get("location")),
        "caption": clean_text(row.get("caption")),
        "C_general_intent": c_general,
        "C_bucket_seed": c_bucket,
        "R_hard_constraints": pipe_join(hard),
        "R_soft_constraints": pipe_join(soft),
        "I_instrumentation": pipe_join(instruments),
        "U_residual_instruction": residual,
        "genre": pipe_join(clean_list(row.get("genre"))),
        "mood": pipe_join(clean_list(row.get("mood"))),
        "key": clean_text(row.get("key")),
        "time_signature": clean_text(row.get("time_signature")),
        "tempo": clean_text(row.get("tempo")),
        "tempo_word": clean_text(row.get("tempo_word")),
        "duration": clean_text(row.get("duration")),
        "duration_word": clean_text(row.get("duration_word")),
        "chord_summary": pipe_join(chords),
        "test_set": clean_text(row.get("test_set")),
    }


def load_metadata_rows(jsonl_path: Path, wanted_ids: set[str], limit: int | None) -> pd.DataFrame:
    rows = []
    for row in iter_jsonl(jsonl_path):
        row_id = str(row["row_id"])
        if row_id not in wanted_ids:
            continue
        row["row_id"] = row_id
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 4: build C/R/I/U prompt-skill table directly from MidiCaps metadata."
    )
    parser.add_argument("--jsonl", required=True, help="MidiCaps train.json JSONL path.")
    parser.add_argument("--skill-vectors", default="outputs/p02_skill_basis_sparse01/skill_vectors.csv")
    parser.add_argument("--out-dir", default="outputs/p02_prompt_skill_table")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-genres", type=int, default=2)
    parser.add_argument("--top-moods", type=int, default=5)
    parser.add_argument("--top-instruments", type=int, default=12)
    parser.add_argument("--top-chords", type=int, default=8)
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl).resolve()
    skill_path = Path(args.skill_vectors).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    skills = pd.read_csv(skill_path)
    skills["row_id"] = skills["row_id"].astype(str)
    skill_cols = [c for c in skills.columns if c.startswith("skill_")]
    wanted_ids = set(skills["row_id"].tolist())

    metadata = load_metadata_rows(jsonl_path, wanted_ids, args.limit)
    if metadata.empty:
        raise ValueError("No metadata rows matched skill_vectors row_id values")

    decomp_rows = [
        build_decomposition(row.to_dict(), args.top_genres, args.top_moods, args.top_instruments, args.top_chords)
        for _, row in metadata.iterrows()
    ]
    decomp = pd.DataFrame(decomp_rows, columns=OUTPUT_BASE_COLS)
    decomp["row_id"] = decomp["row_id"].astype(str)

    keep_skill = [c for c in ["row_id", "location", "key", "time_signature", "tempo", "duration"] if c in skills.columns] + skill_cols
    table = decomp.merge(skills[keep_skill], on="row_id", how="left", suffixes=("", "_skill"))
    for redundant in ["location_skill", "key_skill", "time_signature_skill", "tempo_skill", "duration_skill"]:
        if redundant in table.columns:
            table = table.drop(columns=[redundant])

    decomp_path = out_dir / "prompt_decompositions_metadata.csv"
    table_path = out_dir / "prompt_skill_table.csv"
    report_path = out_dir / "prompt_skill_table_report.json"
    decomp.to_csv(decomp_path, index=False, quoting=csv.QUOTE_MINIMAL)
    table.to_csv(table_path, index=False, quoting=csv.QUOTE_MINIMAL)

    bucket_counts = table["C_bucket_seed"].value_counts()
    intent_counts = table["C_general_intent"].value_counts()
    report = {
        "jsonl": str(jsonl_path),
        "skill_vectors": str(skill_path),
        "rows": int(len(table)),
        "skill_cols": int(len(skill_cols)),
        "missing_skill_rows": int(table[skill_cols].isna().all(axis=1).sum()) if skill_cols else int(len(table)),
        "unique_C_general_intent": int(table["C_general_intent"].nunique()),
        "unique_C_bucket_seed": int(table["C_bucket_seed"].nunique()),
        "C_bucket_seed_top20": bucket_counts.head(20).to_dict(),
        "C_general_intent_top20": intent_counts.head(20).to_dict(),
        "top_genres": int(args.top_genres),
        "top_moods": int(args.top_moods),
        "top_instruments": int(args.top_instruments),
        "top_chords": int(args.top_chords),
        "outputs": {
            "decompositions": str(decomp_path),
            "prompt_skill_table": str(table_path),
            "report": str(report_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(table.head(5)[OUTPUT_BASE_COLS].to_string(index=False))


if __name__ == "__main__":
    main()