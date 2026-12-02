from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

try:
    import pretty_midi
except ImportError as exc:  # pragma: no cover
    raise ImportError("pretty_midi is required. Install with: pip install pretty_midi") from exc

try:
    from music21 import converter
except ImportError as exc:  # pragma: no cover
    raise ImportError("music21 is required. Install with: pip install music21") from exc


@dataclass(frozen=True)
class NoteRecord:
    pitch: int
    start: float
    end: float
    duration: float
    velocity: int
    instrument_index: int
    program: int
    is_drum: bool
    name: str


def load_pretty_midi(midi_path: str):
    return pretty_midi.PrettyMIDI(str(midi_path))


def nonempty_instruments(pm) -> list:
    return [inst for inst in pm.instruments if len(inst.notes) > 0]


def collect_notes(pm, include_drums: bool = True, drums_only: bool = False) -> List[NoteRecord]:
    records: List[NoteRecord] = []
    for idx, inst in enumerate(pm.instruments):
        if len(inst.notes) == 0:
            continue
        if drums_only and not inst.is_drum:
            continue
        if not include_drums and inst.is_drum:
            continue
        for n in inst.notes:
            if n.end <= n.start:
                continue
            records.append(
                NoteRecord(
                    pitch=int(n.pitch),
                    start=float(n.start),
                    end=float(n.end),
                    duration=float(n.end - n.start),
                    velocity=int(n.velocity),
                    instrument_index=idx,
                    program=int(inst.program),
                    is_drum=bool(inst.is_drum),
                    name=str(inst.name or ""),
                )
            )
    records.sort(key=lambda r: (r.start, r.pitch, r.end))
    return records


def write_filtered_midi(pm, include_drums: bool = False, drums_only: bool = False) -> str:
    """Write a temporary MIDI file after filtering instruments.

    Used to give music21 a clean non-drum score for key and harmony analysis.
    Caller should remove the returned file when done.
    """
    new_pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    # Preserve tempo map approximately when possible by copying private arrays if present.
    try:
        new_pm._tick_scales = list(pm._tick_scales)
        new_pm.resolution = pm.resolution
    except Exception:
        pass
    for inst in pm.instruments:
        if len(inst.notes) == 0:
            continue
        if drums_only and not inst.is_drum:
            continue
        if not include_drums and inst.is_drum:
            continue
        new_inst = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        for n in inst.notes:
            if n.end > n.start:
                new_inst.notes.append(pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
        if new_inst.notes:
            new_pm.instruments.append(new_inst)
    fd, path = tempfile.mkstemp(suffix=".mid")
    os.close(fd)
    new_pm.write(path)
    return path


def parse_music21_non_drum(pm):
    path = write_filtered_midi(pm, include_drums=False)
    try:
        return converter.parse(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def parse_music21_segment_from_notes(notes: Sequence[NoteRecord], start: float, end: float):
    """Create a temporary non-drum segment MIDI and parse it with music21."""
    import pretty_midi

    new_pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst_map = {}
    for r in notes:
        if r.end <= start or r.start >= end:
            continue
        s = max(r.start, start) - start
        e = min(r.end, end) - start
        if e <= s:
            continue
        key = (r.instrument_index, r.program)
        if key not in inst_map:
            inst_map[key] = pretty_midi.Instrument(program=r.program, is_drum=False, name=r.name)
        inst_map[key].notes.append(pretty_midi.Note(velocity=r.velocity, pitch=r.pitch, start=s, end=e))
    for inst in inst_map.values():
        if inst.notes:
            new_pm.instruments.append(inst)
    if not new_pm.instruments:
        return None
    fd, path = tempfile.mkstemp(suffix=".mid")
    os.close(fd)
    try:
        new_pm.write(path)
        return converter.parse(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
