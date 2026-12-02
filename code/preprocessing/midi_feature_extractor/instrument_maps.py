from __future__ import annotations

GM_FAMILIES = [
    "piano", "chromatic_percussion", "organ", "guitar", "bass", "strings", "ensemble", "brass",
    "reed", "pipe", "synth_lead", "synth_pad", "synth_effects", "ethnic", "percussive", "sound_effects",
]


def program_to_family(program: int) -> str:
    if program is None or program < 0 or program > 127:
        return "unknown"
    return GM_FAMILIES[int(program) // 8]


# General MIDI percussion map, channel 10 (pretty_midi Instrument.is_drum=True).
KICK = {35, 36}
SNARE = {38, 40}
HIHAT = {42, 44, 46}
TOM = {41, 43, 45, 47, 48, 50}
CYMBAL = {49, 51, 52, 55, 57, 59}


def drum_class(pitch: int) -> str:
    p = int(pitch)
    if p in KICK:
        return "kick"
    if p in SNARE:
        return "snare"
    if p in HIHAT:
        return "hihat"
    if p in TOM:
        return "tom"
    if p in CYMBAL:
        return "cymbal"
    return "other"
