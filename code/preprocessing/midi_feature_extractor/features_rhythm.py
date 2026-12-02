from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .common import Context, duration_in_beats, notes_to_arrays, onset_iois_in_beats, unique_onsets
from .utils import entropy_from_counts, operational_syncopation_rate, quantize_float, repeated_ngram_rate, safe_div, metrical_strength_16th


def _duration_weighted_tempi(ctx: Context) -> tuple[float, float]:
    try:
        times, tempi = ctx.pm.get_tempo_changes()
        times = np.asarray(times, dtype=float)
        tempi = np.asarray(tempi, dtype=float)
        if len(tempi) == 0:
            return 120.0, 0.0
        if len(tempi) == 1:
            return float(tempi[0]), 0.0
        end = ctx.duration
        spans = np.diff(np.r_[times, end])
        spans = np.maximum(spans, 0)
        if spans.sum() <= 0:
            return float(np.mean(tempi)), float(np.std(tempi))
        mean = float(np.sum(tempi * spans) / spans.sum())
        std = float(np.sqrt(np.sum(spans * (tempi - mean) ** 2) / spans.sum()))
        return mean, std
    except Exception:
        return 120.0, 0.0


def _entropy_quantized(values, step=0.25):
    vals = [quantize_float(float(v), step) for v in values if np.isfinite(v) and v > 0]
    if not vals:
        return 0.0
    return entropy_from_counts(Counter(vals).values())


def extract_rhythm(ctx: Context) -> dict:
    notes = ctx.pitched_notes
    tempo_mean, tempo_std = _duration_weighted_tempi(ctx)
    if not notes:
        return {
            "tempo_mean_bpm": tempo_mean,
            "tempo_std_bpm": tempo_std,
            "note_density": 0.0,
            "onset_density": 0.0,
            "short_note_ratio": 0.0,
            "long_note_ratio": 0.0,
            "duration_mean_beats": 0.0,
            "duration_std_beats": 0.0,
            "duration_entropy": 0.0,
            "ioi_entropy": 0.0,
            "syncopation_rate": 0.0,
            "beat_strength_alignment": 0.0,
            "duration_ngram_repetition_rate": 0.0,
            "rhythmic_variation_rate": 0.0,
        }
    starts, ends, durs, pitches, velocities = notes_to_arrays(notes)
    dur_beats = duration_in_beats(notes, ctx.beat_duration)
    ioi_beats = onset_iois_in_beats(notes, ctx.beat_duration)
    onsets = unique_onsets(notes)
    duration_tokens = [quantize_float(v, 0.25) for v in dur_beats]
    # Group one representative pitch contour per onset for rhythm variation estimate.
    sorted_by_onset = sorted(notes, key=lambda n: (n.start, n.pitch))
    pitches_seq = [n.pitch for n in sorted_by_onset]
    intervals = [int(np.sign(b - a)) for a, b in zip(pitches_seq[:-1], pitches_seq[1:])]
    # For variation: same duration ngram with multiple interval signs.
    n = 4
    dur_grams = [tuple(duration_tokens[i:i+n]) for i in range(max(0, len(duration_tokens)-n+1))]
    int_grams = [tuple(intervals[i:i+n-1]) for i in range(max(0, len(intervals)-(n-1)+1))]
    mapping = defaultdict(set)
    for dg, ig in zip(dur_grams, int_grams):
        mapping[dg].add(ig)
    repeated_vars = sum(1 for dg, vals in mapping.items() if len(vals) > 1)
    rhythmic_variation = safe_div(repeated_vars, len(mapping))
    strengths = [metrical_strength_16th(o, ctx.beats) for o in onsets]
    return {
        "tempo_mean_bpm": tempo_mean,
        "tempo_std_bpm": tempo_std,
        "note_density": safe_div(len(notes), ctx.duration),
        "onset_density": safe_div(len(onsets), ctx.duration),
        "short_note_ratio": float(np.mean(dur_beats <= 0.5)) if len(dur_beats) else 0.0,
        "long_note_ratio": float(np.mean(dur_beats >= 2.0)) if len(dur_beats) else 0.0,
        "duration_mean_beats": float(np.mean(dur_beats)) if len(dur_beats) else 0.0,
        "duration_std_beats": float(np.std(dur_beats)) if len(dur_beats) else 0.0,
        "duration_entropy": _entropy_quantized(dur_beats, 0.25),
        "ioi_entropy": _entropy_quantized(ioi_beats, 0.25),
        "syncopation_rate": operational_syncopation_rate(starts, ends, ctx.beats),
        "beat_strength_alignment": float(np.mean(strengths)) if strengths else 0.0,
        "duration_ngram_repetition_rate": repeated_ngram_rate(duration_tokens, 4),
        "rhythmic_variation_rate": rhythmic_variation,
    }
