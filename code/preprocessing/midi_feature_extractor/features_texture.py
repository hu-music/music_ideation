from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .common import Context, per_track_notes
from .instrument_maps import GM_FAMILIES, program_to_family
from .utils import entropy_from_counts, safe_div


def _polyphony_stats(notes):
    events = []
    for n in notes:
        events.append((n.start, 1))
        events.append((n.end, -1))
    if not events:
        return 0.0, 0
    # End events before start events at same time to avoid zero-length inflation.
    events.sort(key=lambda x: (x[0], x[1]))
    active = 0
    last_t = events[0][0]
    weighted = 0.0
    total = 0.0
    max_active = 0
    for t, delta in events:
        dt = max(0.0, t - last_t)
        if dt > 0:
            weighted += active * dt
            total += dt
        active += delta
        max_active = max(max_active, active)
        last_t = t
    mean = safe_div(weighted, total)
    return mean, int(max_active)


def _topline_dominance(notes):
    if not notes:
        return 0.0
    # Sweep event intervals. For each interval, identify active notes; highest pitch is top voice.
    points = sorted(set([n.start for n in notes] + [n.end for n in notes]))
    if len(points) < 2:
        return 0.0
    numerator = 0.0
    denominator = 0.0
    for a, b in zip(points[:-1], points[1:]):
        if b <= a:
            continue
        active = [n for n in notes if n.start < b and n.end > a]
        if not active:
            continue
        weight_sum = sum(n.velocity for n in active) * (b - a)
        top_pitch = max(n.pitch for n in active)
        top_weight = sum(n.velocity for n in active if n.pitch == top_pitch) * (b - a)
        numerator += top_weight
        denominator += weight_sum
    return safe_div(numerator, denominator)


def _track_onset_synchrony(track_map):
    if not track_map:
        return 0.0
    onset_to_tracks = defaultdict(set)
    total_onsets = 0
    for tid, notes in track_map.items():
        ons = set(round(n.start, 3) for n in notes)
        total_onsets += len(ons)
        for o in ons:
            onset_to_tracks[o].add(tid)
    if not onset_to_tracks:
        return 0.0
    shared = sum(1 for tracks in onset_to_tracks.values() if len(tracks) >= 2)
    return safe_div(shared, len(onset_to_tracks))


def extract_texture(ctx: Context) -> dict:
    notes = ctx.pitched_notes
    track_map = per_track_notes(notes)
    densities = [safe_div(len(ns), ctx.duration) for ns in track_map.values()]
    mean_pitches = [np.mean([n.pitch for n in ns]) for ns in track_map.values() if ns]
    poly_mean, poly_max = _polyphony_stats(notes)
    # family entropy weighted by note count
    family_counts = Counter()
    for ns in track_map.values():
        if not ns:
            continue
        fam = program_to_family(ns[0].program)
        family_counts[fam] += len(ns)
    return {
        "track_count": int(len(track_map)),
        "instrument_diversity_entropy": entropy_from_counts(family_counts.values()),
        "polyphony_mean": poly_mean,
        "polyphony_max": int(poly_max),
        "track_density_mean": float(np.mean(densities)) if densities else 0.0,
        "track_density_std": float(np.std(densities)) if densities else 0.0,
        "register_separation": float(max(mean_pitches) - min(mean_pitches)) if len(mean_pitches) >= 2 else 0.0,
        "topline_dominance_score": _topline_dominance(notes),
        "track_onset_synchrony": _track_onset_synchrony(track_map),
    }
