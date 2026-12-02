from __future__ import annotations

from collections import Counter

import numpy as np

from .common import Context
from .utils import safe_div


def _iter_chordified_chords(score):
    if score is None:
        return []
    try:
        ch_stream = score.chordify()
    except Exception:
        return []
    chords = []
    try:
        elements = ch_stream.recurse().getElementsByClass('Chord')
    except Exception:
        elements = []
    for ch in elements:
        try:
            if len(ch.pitches) < 2:
                continue
            dur = float(ch.quarterLength or 0.0)
            if dur <= 0:
                dur = 1.0
            chords.append((ch, dur))
        except Exception:
            continue
    return chords


def _chord_label(ch) -> str:
    try:
        root = ch.root().name if ch.root() is not None else "None"
    except Exception:
        root = "None"
    try:
        quality = ch.quality
    except Exception:
        quality = "unknown"
    pcs = tuple(sorted(set(int(p.pitchClass) for p in ch.pitches)))
    return f"{root}:{quality}:{pcs}"


def _quality(ch) -> str:
    try:
        return str(ch.quality).lower()
    except Exception:
        return "unknown"


def _is_consonant(ch) -> bool:
    try:
        return bool(ch.isConsonant())
    except Exception:
        return True


def _has_seventh(ch) -> bool:
    try:
        pcs = sorted(set(p.pitchClass for p in ch.pitches))
        return len(pcs) >= 4
    except Exception:
        return False


def _cadential_closure(chords, key_obj) -> float:
    if not chords or key_obj is None:
        return 0.0
    try:
        from music21 import roman
    except Exception:
        return 0.0
    # Use last two distinct chord labels.
    distinct = []
    last_label = None
    for ch, dur in chords:
        label = _chord_label(ch)
        if label != last_label:
            distinct.append(ch)
            last_label = label
    if not distinct:
        return 0.0
    def rn_name(ch):
        try:
            return str(roman.romanNumeralFromChord(ch, key_obj).figure)
        except Exception:
            return ""
    final = rn_name(distinct[-1])
    final_tonic = final.startswith("I") or final.startswith("i")
    if len(distinct) >= 2:
        prev = rn_name(distinct[-2])
        prev_dom = prev.startswith("V") or prev.startswith("vii") or prev.startswith("#vii")
        if prev_dom and final_tonic:
            return 1.0
    if final_tonic:
        return 0.5
    return 0.0


def extract_harmony(ctx: Context) -> dict:
    chords = _iter_chordified_chords(ctx.music21_score)
    if not chords:
        return {
            "chord_count": 0,
            "chord_change_rate": 0.0,
            "harmonic_rhythm_per_second": 0.0,
            "chord_diversity": 0.0,
            "major_chord_ratio": 0.0,
            "minor_chord_ratio": 0.0,
            "diminished_chord_ratio": 0.0,
            "augmented_chord_ratio": 0.0,
            "seventh_chord_ratio": 0.0,
            "dissonant_chord_ratio": 0.0,
            "cadential_closure_score": 0.0,
        }
    labels = [_chord_label(ch) for ch, _ in chords]
    durs = np.asarray([dur for _, dur in chords], dtype=float)
    total_q = float(durs.sum()) if durs.sum() > 0 else 1.0
    changes = sum(1 for a, b in zip(labels[:-1], labels[1:]) if a != b)
    qualities = [_quality(ch) for ch, _ in chords]
    def q_ratio(name):
        return safe_div(sum(d for q, d in zip(qualities, durs) if q == name), total_q)
    seventh = safe_div(sum(d for (ch, d) in chords if _has_seventh(ch)), total_q)
    dissonant = safe_div(sum(d for (ch, d) in chords if not _is_consonant(ch)), total_q)
    return {
        "chord_count": int(len(chords)),
        "chord_change_rate": safe_div(changes, ctx.duration),
        "harmonic_rhythm_per_second": safe_div(len(chords), ctx.duration),
        "chord_diversity": safe_div(len(set(labels)), len(chords)),
        "major_chord_ratio": q_ratio("major"),
        "minor_chord_ratio": q_ratio("minor"),
        "diminished_chord_ratio": q_ratio("diminished"),
        "augmented_chord_ratio": q_ratio("augmented"),
        "seventh_chord_ratio": seventh,
        "dissonant_chord_ratio": dissonant,
        "cadential_closure_score": _cadential_closure(chords, ctx.key_obj),
    }
