from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

from .common import Context
from .io import NoteRecord, parse_music21_segment_from_notes
from .utils import diatonic_scale_pcs, dominant_pc, pc_name_to_int, safe_div


def _key_label(key_obj) -> tuple[str, str, str, int, float, float]:
    if key_obj is None:
        return "unknown", "unknown", "unknown", -1, 0.0, 0.0
    try:
        tonic = str(key_obj.tonic.name).replace('-', 'b')
    except Exception:
        tonic = "unknown"
    try:
        mode = str(key_obj.mode).lower()
    except Exception:
        mode = "unknown"
    label = f"{tonic} {mode}" if tonic != "unknown" else "unknown"
    pc = pc_name_to_int(tonic)
    corr = float(getattr(key_obj, "correlationCoefficient", 0.0) or 0.0)
    certainty = 0.0
    try:
        certainty = float(key_obj.tonalCertainty())
    except Exception:
        try:
            certainty = float(getattr(key_obj, "tonalCertainty", 0.0) or 0.0)
        except Exception:
            certainty = 0.0
    return label, tonic, mode, pc, corr, certainty


def _duration_weighted_pc_mass(notes: Sequence[NoteRecord]) -> dict[int, float]:
    counts = {pc: 0.0 for pc in range(12)}
    total = 0.0
    for n in notes:
        counts[n.pitch % 12] += n.duration
        total += n.duration
    if total <= 0:
        return counts
    return {pc: v / total for pc, v in counts.items()}


def _analyze_key(score):
    if score is None:
        return None
    try:
        return score.analyze("key")
    except Exception:
        try:
            return score.analyze("key.krumhanslschmuckler")
        except Exception:
            return None


def _segment_key_consistency(ctx: Context, global_label: str) -> tuple[float, float]:
    notes = ctx.pitched_notes
    if not notes or global_label == "unknown" or ctx.duration <= 0:
        return 0.0, 0.0
    # Use approximately 8-beat local windows. This is deterministic and documented.
    window = max(4.0 * ctx.beat_duration, 1.0)
    labels = []
    start = 0.0
    while start < ctx.duration:
        end = min(ctx.duration, start + window)
        seg_notes = [n for n in notes if n.end > start and n.start < end]
        if len(seg_notes) >= 6:
            try:
                seg_score = parse_music21_segment_from_notes(seg_notes, start, end)
                k = _analyze_key(seg_score)
                label, *_ = _key_label(k)
                if label != "unknown":
                    labels.append(label)
            except Exception:
                pass
        start += window
    if not labels:
        return 0.0, 0.0
    consistency = safe_div(sum(1 for l in labels if l == global_label), len(labels))
    if len(labels) < 2:
        change_rate = 0.0
    else:
        change_rate = safe_div(sum(1 for a, b in zip(labels[:-1], labels[1:]) if a != b), len(labels) - 1)
    return consistency, change_rate


def extract_tonality(ctx: Context) -> dict:
    key_obj = ctx.key_obj or _analyze_key(ctx.music21_score)
    ctx.key_obj = key_obj
    label, tonic, mode, tonic_pc, corr, certainty = _key_label(key_obj)
    pc_mass = _duration_weighted_pc_mass(ctx.pitched_notes)
    scale_pcs = diatonic_scale_pcs(tonic_pc, mode)
    total_dur = sum(n.duration for n in ctx.pitched_notes)
    in_key_dur = sum(n.duration for n in ctx.pitched_notes if (n.pitch % 12) in scale_pcs)
    in_key = safe_div(in_key_dur, total_dur)
    dom = dominant_pc(tonic_pc)
    consistency, change_rate = _segment_key_consistency(ctx, label)
    return {
        "estimated_key": label,
        "estimated_tonic": tonic,
        "estimated_mode": mode,
        "is_major": 1 if mode == "major" else 0,
        "is_minor": 1 if mode == "minor" else 0,
        "key_correlation": corr,
        "tonal_certainty": certainty,
        "in_key_ratio": in_key,
        "chromatic_ratio": 1.0 - in_key if total_dur > 0 else 0.0,
        "tonic_pitch_mass": pc_mass.get(tonic_pc, 0.0) if tonic_pc >= 0 else 0.0,
        "dominant_pitch_mass": pc_mass.get(dom, 0.0) if dom >= 0 else 0.0,
        "segment_key_consistency": consistency,
        "segment_key_change_rate": change_rate,
    }
