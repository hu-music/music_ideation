from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .common import Context
from .instrument_maps import drum_class
from .utils import entropy_from_counts, metrical_strength_16th, operational_syncopation_rate, repeated_ngram_rate, safe_div


def _bar_profiles(ctx: Context):
    notes = ctx.drum_notes
    if not notes or ctx.duration <= 0:
        return []
    window = max(4.0 * ctx.beat_duration, 1.0)
    profiles = []
    t = 0.0
    classes = ["kick", "snare", "hihat", "tom", "cymbal", "other"]
    while t < ctx.duration:
        e = min(ctx.duration, t + window)
        prof = np.zeros(len(classes), dtype=float)
        seg = [n for n in notes if t <= n.start < e]
        for n in seg:
            prof[classes.index(drum_class(n.pitch))] += 1
        if prof.sum() > 0:
            prof = prof / prof.sum()
        profiles.append(prof)
        t += window
    return profiles


def _groove_regularity(ctx: Context) -> float:
    profiles = [p for p in _bar_profiles(ctx) if p.sum() > 0]
    if len(profiles) < 2:
        return 0.0
    sims = []
    for i in range(len(profiles)):
        for j in range(i + 1, len(profiles)):
            denom = np.linalg.norm(profiles[i]) * np.linalg.norm(profiles[j])
            sims.append(float(np.dot(profiles[i], profiles[j]) / denom) if denom > 1e-12 else 0.0)
    return float(np.mean(sims)) if sims else 0.0


def _drum_fill_rate(ctx: Context) -> float:
    notes = ctx.drum_notes
    if not notes:
        return 0.0
    window = max(4.0 * ctx.beat_duration, 1.0)
    counts = []
    t = 0.0
    while t < ctx.duration:
        e = min(ctx.duration, t + window)
        counts.append(sum(1 for n in notes if t <= n.start < e))
        t += window
    if len(counts) < 2:
        return 0.0
    arr = np.asarray(counts, dtype=float)
    threshold = arr.mean() + arr.std()
    return safe_div(np.sum(arr > threshold), len(arr))


def extract_drum(ctx: Context) -> dict:
    notes = ctx.drum_notes
    counts = Counter(drum_class(n.pitch) for n in notes)
    starts = np.asarray([n.start for n in notes], dtype=float)
    ends = np.asarray([n.end for n in notes], dtype=float)
    classes_seq = [drum_class(n.pitch) for n in sorted(notes, key=lambda n: (n.start, n.pitch))]
    return {
        "has_drums": 1 if notes else 0,
        "drum_note_density": safe_div(len(notes), ctx.duration),
        "kick_density": safe_div(counts.get("kick", 0), ctx.duration),
        "snare_density": safe_div(counts.get("snare", 0), ctx.duration),
        "hihat_density": safe_div(counts.get("hihat", 0), ctx.duration),
        "tom_density": safe_div(counts.get("tom", 0), ctx.duration),
        "cymbal_density": safe_div(counts.get("cymbal", 0), ctx.duration),
        "drum_entropy": entropy_from_counts(counts.values()),
        "drum_syncopation_rate": operational_syncopation_rate(starts, ends, ctx.beats) if notes else 0.0,
        "drum_pattern_repetition_rate": repeated_ngram_rate(classes_seq, 4),
        "groove_regularity": _groove_regularity(ctx),
        "drum_fill_rate": _drum_fill_rate(ctx),
    }
