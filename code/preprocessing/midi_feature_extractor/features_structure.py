from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .common import Context
from .features_topline import extract_topline_notes
from .utils import cosine_distance, cosine_similarity, quantize_float, repeated_ngram_rate, repeated_ngram_type_count, safe_div, slope_over_index


def _topline_sequences(ctx: Context):
    tl = extract_topline_notes(ctx.pitched_notes)
    pitches = [n.pitch for n in tl]
    durations = [quantize_float(n.duration / max(ctx.beat_duration, 1e-12), 0.25) for n in tl]
    intervals = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
    signs = [int(np.sign(v)) for v in intervals]
    # interval ngram is one shorter than pitch ngram; for n=4 notes, use 3 intervals + 4 durations.
    return tl, pitches, durations, intervals, signs


def _motivic_variation_rate(durations, signs, n=4):
    if len(durations) < n or len(signs) < n - 1:
        return 0.0
    dur_grams = [tuple(durations[i:i+n]) for i in range(len(durations) - n + 1)]
    sign_grams = [tuple(signs[i:i+n-1]) for i in range(len(signs) - (n-1) + 1)]
    sign_to_durs = defaultdict(set)
    dur_to_signs = defaultdict(set)
    for sg, dg in zip(sign_grams, dur_grams):
        sign_to_durs[sg].add(dg)
        dur_to_signs[dg].add(sg)
    varied_sign = sum(1 for vals in sign_to_durs.values() if len(vals) > 1)
    varied_dur = sum(1 for vals in dur_to_signs.values() if len(vals) > 1)
    denom = len(sign_to_durs) + len(dur_to_signs)
    return safe_div(varied_sign + varied_dur, denom)


def _interval_rhythm_patterns(durations, intervals, n=4):
    if len(durations) < n or len(intervals) < n - 1:
        return []
    # Transposition-invariant: intervals plus durations.
    pats = []
    for i in range(len(durations) - n + 1):
        int_part = tuple(int(v) for v in intervals[i:i+n-1])
        dur_part = tuple(durations[i:i+n])
        pats.append((int_part, dur_part))
    return pats


def _pattern_reuse_rate(patterns):
    if not patterns:
        return 0.0
    counts = Counter(patterns)
    return safe_div(sum(c for c in counts.values() if c > 1), len(patterns))


def _pattern_count(patterns):
    if not patterns:
        return 0
    counts = Counter(patterns)
    return int(sum(1 for c in counts.values() if c > 1))


def _window_summaries(ctx: Context):
    notes = ctx.pitched_notes
    if not notes or ctx.duration <= 0:
        return []
    window = max(4.0 * ctx.beat_duration, 1.0)  # approximately one 4/4 bar if no time signature is parsed
    summaries = []
    t = 0.0
    while t < ctx.duration:
        e = min(ctx.duration, t + window)
        seg = [n for n in notes if n.start < e and n.end > t]
        pc = np.zeros(12, dtype=float)
        density = safe_div(len(seg), e - t)
        mean_pitch = float(np.mean([n.pitch for n in seg])) if seg else 0.0
        mean_velocity = float(np.mean([n.velocity for n in seg])) if seg else 0.0
        for n in seg:
            overlap = max(0.0, min(n.end, e) - max(n.start, t))
            pc[n.pitch % 12] += overlap
        if pc.sum() > 0:
            pc = pc / pc.sum()
        summaries.append({"pc": pc, "density": density, "mean_pitch": mean_pitch, "mean_velocity": mean_velocity})
        t += window
    return summaries


def extract_structure(ctx: Context) -> dict:
    tl, pitches, durations, intervals, signs = _topline_sequences(ctx)
    n = 4
    interval_rhythm = _interval_rhythm_patterns(durations, intervals, n)
    summaries = _window_summaries(ctx)
    pcs = [s["pc"] for s in summaries if s["pc"].sum() > 0]
    if len(pcs) >= 2:
        sims = []
        for i in range(len(pcs)):
            for j in range(i + 1, len(pcs)):
                sims.append(cosine_similarity(pcs[i], pcs[j]))
        bar_self = float(np.mean(sims)) if sims else 0.0
    else:
        bar_self = 0.0
    if len(summaries) >= 2:
        mid = len(summaries) // 2
        def half_vec(part):
            if not part:
                return np.zeros(15)
            pc = np.mean([s["pc"] for s in part], axis=0)
            extra = np.asarray([
                np.mean([s["density"] for s in part]),
                np.mean([s["mean_pitch"] for s in part]),
                np.mean([s["mean_velocity"] for s in part]),
            ], dtype=float)
            return np.r_[pc, extra]
        section_contrast = cosine_distance(half_vec(summaries[:mid]), half_vec(summaries[mid:]))
    else:
        section_contrast = 0.0
    density_slope = slope_over_index([s["density"] for s in summaries])
    pitch_slope = slope_over_index([s["mean_pitch"] for s in summaries])
    velocity_slope = slope_over_index([s["mean_velocity"] for s in summaries])
    return {
        "pitch_ngram_repetition_rate": repeated_ngram_rate(pitches, n),
        "rhythm_ngram_repetition_rate": repeated_ngram_rate(durations, n),
        "interval_rhythm_ngram_repetition_rate": _pattern_reuse_rate(interval_rhythm),
        "motivic_pattern_count": _pattern_count(interval_rhythm),
        "motivic_pattern_reuse_rate": _pattern_reuse_rate(interval_rhythm),
        "motivic_pattern_variation_rate": _motivic_variation_rate(durations, signs, n),
        "bar_self_similarity": bar_self,
        "section_contrast": section_contrast,
        "density_development_slope": density_slope,
        "pitch_development_slope": pitch_slope,
        "velocity_development_slope": velocity_slope,
        "development_slope_norm": float(np.linalg.norm([density_slope, pitch_slope, velocity_slope])),
    }
