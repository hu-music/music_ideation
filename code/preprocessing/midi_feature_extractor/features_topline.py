from __future__ import annotations

from collections import Counter

import numpy as np

from .common import Context
from .io import NoteRecord
from .utils import entropy_from_counts, safe_div


def extract_topline_notes(notes: list[NoteRecord], ndigits: int = 4) -> list[NoteRecord]:
    """Extract an operational top-line sequence.

    At each distinct onset, choose the highest-pitched non-drum note starting at that onset.
    This is NOT asserted to be the human-perceived melody; it is a reproducible top-line
    descriptor for multi-track MIDI with no melody annotation.
    """
    by_onset = {}
    for n in notes:
        key = round(n.start, ndigits)
        cur = by_onset.get(key)
        if cur is None or n.pitch > cur.pitch or (n.pitch == cur.pitch and n.velocity > cur.velocity):
            by_onset[key] = n
    return [by_onset[k] for k in sorted(by_onset.keys())]


def extract_topline(ctx: Context) -> dict:
    topline = extract_topline_notes(ctx.pitched_notes)
    if not topline:
        return {
            "topline_mean_pitch": 0.0,
            "topline_pitch_range": 0.0,
            "topline_pitch_std": 0.0,
            "topline_high_register_ratio": 0.0,
            "topline_low_register_ratio": 0.0,
            "topline_upward_motion_ratio": 0.0,
            "topline_downward_motion_ratio": 0.0,
            "topline_stepwise_motion_ratio": 0.0,
            "topline_leap_ratio": 0.0,
            "topline_interval_diversity": 0.0,
            "topline_contour_direction_change_rate": 0.0,
            "topline_repeated_pitch_ratio": 0.0,
        }
    pitches = np.asarray([n.pitch for n in topline], dtype=float)
    intervals = np.diff(pitches)
    nonzero = intervals[intervals != 0]
    signs = np.sign(nonzero)
    if len(signs) >= 2:
        dir_changes = np.sum(signs[1:] != signs[:-1])
        direction_change_rate = safe_div(dir_changes, len(signs) - 1)
    else:
        direction_change_rate = 0.0
    interval_counts = Counter(intervals.astype(int).tolist()) if len(intervals) else Counter()
    return {
        "topline_mean_pitch": float(np.mean(pitches)),
        "topline_pitch_range": float(np.max(pitches) - np.min(pitches)) if len(pitches) else 0.0,
        "topline_pitch_std": float(np.std(pitches)) if len(pitches) else 0.0,
        "topline_high_register_ratio": float(np.mean(pitches >= 72)) if len(pitches) else 0.0,
        "topline_low_register_ratio": float(np.mean(pitches < 60)) if len(pitches) else 0.0,
        "topline_upward_motion_ratio": float(np.mean(intervals > 0)) if len(intervals) else 0.0,
        "topline_downward_motion_ratio": float(np.mean(intervals < 0)) if len(intervals) else 0.0,
        "topline_stepwise_motion_ratio": float(np.mean((np.abs(intervals) >= 1) & (np.abs(intervals) <= 2))) if len(intervals) else 0.0,
        "topline_leap_ratio": float(np.mean(np.abs(intervals) > 2)) if len(intervals) else 0.0,
        "topline_interval_diversity": entropy_from_counts(interval_counts.values()),
        "topline_contour_direction_change_rate": direction_change_rate,
        "topline_repeated_pitch_ratio": float(np.mean(intervals == 0)) if len(intervals) else 0.0,
    }
