from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

EPS = 1e-12


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    if b is None or abs(b) < EPS:
        return default
    return float(a) / float(b)


def entropy_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray(list(counts), dtype=float)
    total = arr.sum()
    if total <= 0:
        return 0.0
    p = arr[arr > 0] / total
    return float(-(p * np.log(p)).sum())


def normalized_entropy_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray(list(counts), dtype=float)
    nz = np.count_nonzero(arr > 0)
    if nz <= 1:
        return 0.0
    return float(entropy_from_counts(arr) / math.log(nz))


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) == 0 or w.sum() <= 0:
        return 0.0
    return float(np.sum(v * w) / np.sum(w))


def weighted_std(values: Sequence[float], weights: Sequence[float]) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) == 0 or w.sum() <= 0:
        return 0.0
    mu = weighted_mean(v, w)
    return float(np.sqrt(np.sum(w * (v - mu) ** 2) / np.sum(w)))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom <= EPS:
        return 0.0
    return float(np.dot(x, y) / denom)


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(1.0 - cosine_similarity(a, b))


def get_pitch_class(pitch: int) -> int:
    return int(pitch) % 12


def quantize_float(value: float, step: float = 0.25) -> float:
    if step <= 0:
        return float(value)
    return float(round(value / step) * step)


def ngrams(seq: Sequence, n: int) -> List[Tuple]:
    if n <= 0 or len(seq) < n:
        return []
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def repeated_ngram_rate(seq: Sequence, n: int = 4) -> float:
    grams = ngrams(seq, n)
    if not grams:
        return 0.0
    counts = Counter(grams)
    repeated_occ = sum(c for c in counts.values() if c > 1)
    return safe_div(repeated_occ, len(grams))


def repeated_ngram_type_count(seq: Sequence, n: int = 4) -> int:
    grams = ngrams(seq, n)
    counts = Counter(grams)
    return int(sum(1 for c in counts.values() if c > 1))


def slope_over_index(values: Sequence[float]) -> float:
    y = np.asarray(values, dtype=float)
    if len(y) < 2 or np.allclose(y, y[0]):
        return 0.0
    x = np.arange(len(y), dtype=float)
    x = (x - x.mean()) / (x.std() + EPS)
    y_std = y.std()
    if y_std > EPS:
        y = (y - y.mean()) / y_std
    else:
        y = y - y.mean()
    return float(np.polyfit(x, y, 1)[0])


def pc_name_to_int(name: str) -> int:
    # Normalize common music21 tonic names.
    if not name:
        return -1
    n = name.replace('-', 'b').replace('♭', 'b').replace('♯', '#')
    base = {
        'C': 0, 'B#': 0,
        'C#': 1, 'Db': 1,
        'D': 2,
        'D#': 3, 'Eb': 3,
        'E': 4, 'Fb': 4,
        'E#': 5, 'F': 5,
        'F#': 6, 'Gb': 6,
        'G': 7,
        'G#': 8, 'Ab': 8,
        'A': 9,
        'A#': 10, 'Bb': 10,
        'B': 11, 'Cb': 11,
    }
    return base.get(n, -1)


def diatonic_scale_pcs(tonic_pc: int, mode: str) -> set[int]:
    if tonic_pc < 0:
        return set()
    mode_l = (mode or '').lower()
    if mode_l == 'minor':
        intervals = [0, 2, 3, 5, 7, 8, 10]  # natural minor operational definition
    else:
        intervals = [0, 2, 4, 5, 7, 9, 11]
    return {(tonic_pc + i) % 12 for i in intervals}


def dominant_pc(tonic_pc: int) -> int:
    return (tonic_pc + 7) % 12 if tonic_pc >= 0 else -1


def beat_unit_converter(beats: Sequence[float]):
    beat_arr = np.asarray(beats, dtype=float)
    if len(beat_arr) >= 2:
        beat_dur = float(np.median(np.diff(beat_arr)))
        if beat_dur > EPS:
            return beat_dur
    return 0.5  # fallback: 120 bpm


def time_to_nearest_beat_index(t: float, beats: Sequence[float]) -> int:
    if len(beats) == 0:
        return 0
    return int(np.argmin(np.abs(np.asarray(beats) - t)))


def metrical_strength_16th(t: float, beats: Sequence[float]) -> float:
    """Return operational metrical strength on a 16th-note grid.

    1.0 downbeat-like four-beat cycle boundary, 0.75 beat, 0.5 eighth, 0.25 sixteenth.
    This is deterministic and documented; it is not a full metrical parser.
    """
    if len(beats) < 2:
        return 0.0
    beats_arr = np.asarray(beats, dtype=float)
    idx = np.searchsorted(beats_arr, t, side='right') - 1
    idx = int(np.clip(idx, 0, len(beats_arr) - 2))
    beat_len = beats_arr[idx + 1] - beats_arr[idx]
    if beat_len <= EPS:
        return 0.0
    pos = (t - beats_arr[idx]) / beat_len
    grid = round(pos * 4) / 4.0
    # beat index modulo 4 approximates downbeat when no bar information is used.
    if abs(grid) < 0.08:
        return 1.0 if idx % 4 == 0 else 0.75
    if abs(grid - 0.5) < 0.08:
        return 0.5
    if abs(grid - 0.25) < 0.08 or abs(grid - 0.75) < 0.08:
        return 0.25
    return 0.1


def operational_syncopation_rate(onsets: Sequence[float], ends: Sequence[float], beats: Sequence[float]) -> float:
    """Operational syncopation rate.

    An event is counted as syncopated if it starts on a weak subdivision (<0.5 strength)
    and sustains across the next stronger beat/subdivision without another onset exactly
    on that stronger point. This feature is deterministic; it should be reported as
    operational_syncopation, not as a complete musicological syncopation analysis.
    """
    if len(onsets) == 0 or len(beats) < 2:
        return 0.0
    beat_len = float(np.median(np.diff(np.asarray(beats))))
    if beat_len <= EPS:
        return 0.0
    onset_set = set(round(float(o), 3) for o in onsets)
    count = 0
    for o, e in zip(onsets, ends):
        s = metrical_strength_16th(o, beats)
        if s >= 0.5:
            continue
        # next beat boundary
        beat_idx = np.searchsorted(beats, o, side='right')
        candidates = []
        if beat_idx < len(beats):
            candidates.append(float(beats[beat_idx]))
        # next half beat
        prev_idx = max(0, beat_idx - 1)
        if prev_idx < len(beats):
            candidates.append(float(beats[prev_idx] + 0.5 * beat_len))
        stronger = [b for b in candidates if b > o + 1e-4 and metrical_strength_16th(b, beats) > s]
        if stronger:
            ns = min(stronger)
            if e > ns + 1e-4 and round(ns, 3) not in onset_set:
                count += 1
    return safe_div(count, len(onsets))
