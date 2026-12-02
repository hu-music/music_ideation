from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .io import NoteRecord
from .utils import EPS, beat_unit_converter, safe_div


@dataclass
class Context:
    pm: object
    midi_path: str
    duration: float
    beats: np.ndarray
    beat_duration: float
    all_notes: List[NoteRecord]
    pitched_notes: List[NoteRecord]
    drum_notes: List[NoteRecord]
    music21_score: object | None = None
    key_obj: object | None = None


def get_beats(pm) -> np.ndarray:
    try:
        beats = np.asarray(pm.get_beats(), dtype=float)
        if len(beats) >= 2:
            return beats
    except Exception:
        pass
    # fallback uniform beat grid from tempo mean
    duration = float(pm.get_end_time()) if pm is not None else 0.0
    tempo = 120.0
    try:
        _, tempi = pm.get_tempo_changes()
        if len(tempi):
            tempo = float(np.mean(tempi))
    except Exception:
        pass
    beat_len = 60.0 / max(tempo, 1e-6)
    if duration <= 0:
        return np.array([], dtype=float)
    return np.arange(0, duration + beat_len, beat_len, dtype=float)


def notes_to_arrays(notes: Sequence[NoteRecord]):
    starts = np.asarray([n.start for n in notes], dtype=float)
    ends = np.asarray([n.end for n in notes], dtype=float)
    durs = np.asarray([n.duration for n in notes], dtype=float)
    pitches = np.asarray([n.pitch for n in notes], dtype=int)
    velocities = np.asarray([n.velocity for n in notes], dtype=float)
    return starts, ends, durs, pitches, velocities


def per_track_notes(notes: Sequence[NoteRecord]) -> Dict[int, List[NoteRecord]]:
    d: Dict[int, List[NoteRecord]] = defaultdict(list)
    for n in notes:
        d[n.instrument_index].append(n)
    return dict(d)


def unique_onsets(notes: Sequence[NoteRecord], ndigits: int = 4) -> list[float]:
    return sorted(set(round(float(n.start), ndigits) for n in notes))


def duration_in_beats(notes: Sequence[NoteRecord], beat_duration: float) -> np.ndarray:
    if beat_duration <= EPS:
        beat_duration = 0.5
    return np.asarray([n.duration / beat_duration for n in notes], dtype=float)


def onset_iois_in_beats(notes: Sequence[NoteRecord], beat_duration: float) -> np.ndarray:
    ons = unique_onsets(notes)
    if len(ons) < 2:
        return np.asarray([], dtype=float)
    return np.diff(np.asarray(ons)) / max(beat_duration, EPS)
