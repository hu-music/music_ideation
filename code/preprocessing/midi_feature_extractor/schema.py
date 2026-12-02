"""Ordered feature schema for single-MIDI feature extraction.

Types:
    continuous: real-valued scalar
    count: non-negative integer scalar
    binary: 0/1 scalar
    categorical: string-valued scalar, optionally one-hot encoded downstream

No corpus-level or human-reference features are included in this schema.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List


@dataclass(frozen=True)
class FeatureSpec:
    category: str
    name: str
    dtype: str
    description: str


FEATURE_SPECS: List[FeatureSpec] = [
    # Global
    FeatureSpec("global", "duration_sec", "continuous", "MIDI end time in seconds."),
    FeatureSpec("global", "num_tracks_total", "count", "Number of non-empty MIDI instruments/tracks."),
    FeatureSpec("global", "num_tracks_pitched", "count", "Number of non-drum non-empty instruments/tracks."),
    FeatureSpec("global", "num_tracks_drum", "count", "Number of non-empty drum instruments/tracks."),
    FeatureSpec("global", "num_notes_total", "count", "Total notes, including drums."),
    FeatureSpec("global", "num_notes_pitched", "count", "Total non-drum pitched notes."),
    FeatureSpec("global", "notes_per_second_pitched", "continuous", "Non-drum pitched notes per second."),
    FeatureSpec("global", "active_track_ratio", "continuous", "Non-empty instruments divided by all parsed instruments."),

    # Tonality
    FeatureSpec("tonality", "estimated_key", "categorical", "Global key label from music21 key analysis on non-drum material."),
    FeatureSpec("tonality", "estimated_tonic", "categorical", "Tonic pitch class name from music21 key analysis."),
    FeatureSpec("tonality", "estimated_mode", "categorical", "Mode from music21 key analysis, usually major/minor."),
    FeatureSpec("tonality", "is_major", "binary", "1 if estimated mode is major."),
    FeatureSpec("tonality", "is_minor", "binary", "1 if estimated mode is minor."),
    FeatureSpec("tonality", "key_correlation", "continuous", "music21 key-analysis correlation coefficient if available."),
    FeatureSpec("tonality", "tonal_certainty", "continuous", "music21 Key.tonalCertainty() if available."),
    FeatureSpec("tonality", "in_key_ratio", "continuous", "Duration-weighted ratio of pitched notes inside the estimated diatonic scale."),
    FeatureSpec("tonality", "chromatic_ratio", "continuous", "1 - in_key_ratio."),
    FeatureSpec("tonality", "tonic_pitch_mass", "continuous", "Duration-weighted pitch-class mass on the tonic."),
    FeatureSpec("tonality", "dominant_pitch_mass", "continuous", "Duration-weighted pitch-class mass on the dominant."),
    FeatureSpec("tonality", "segment_key_consistency", "continuous", "Fraction of local windows whose music21-estimated key matches the global key."),
    FeatureSpec("tonality", "segment_key_change_rate", "continuous", "Number of adjacent local key changes divided by number of valid transitions."),

    # Rhythm
    FeatureSpec("rhythm", "tempo_mean_bpm", "continuous", "Mean tempo from MIDI tempo changes, weighted by duration."),
    FeatureSpec("rhythm", "tempo_std_bpm", "continuous", "Duration-weighted standard deviation of MIDI tempo changes."),
    FeatureSpec("rhythm", "note_density", "continuous", "Pitched-note count divided by duration seconds."),
    FeatureSpec("rhythm", "onset_density", "continuous", "Unique pitched onsets divided by duration seconds."),
    FeatureSpec("rhythm", "short_note_ratio", "continuous", "Fraction of pitched notes with duration <= 0.5 beat."),
    FeatureSpec("rhythm", "long_note_ratio", "continuous", "Fraction of pitched notes with duration >= 2 beats."),
    FeatureSpec("rhythm", "duration_mean_beats", "continuous", "Mean pitched-note duration in beat units."),
    FeatureSpec("rhythm", "duration_std_beats", "continuous", "Standard deviation of pitched-note duration in beat units."),
    FeatureSpec("rhythm", "duration_entropy", "continuous", "Entropy of quantized pitched-note durations in beat units."),
    FeatureSpec("rhythm", "ioi_entropy", "continuous", "Entropy of quantized inter-onset intervals in beat units."),
    FeatureSpec("rhythm", "syncopation_rate", "continuous", "Rate of operational syncopation events among pitched onsets."),
    FeatureSpec("rhythm", "beat_strength_alignment", "continuous", "Mean metrical strength of pitched onsets on a 16th-note grid."),
    FeatureSpec("rhythm", "duration_ngram_repetition_rate", "continuous", "Rate of repeated duration n-gram occurrences."),
    FeatureSpec("rhythm", "rhythmic_variation_rate", "continuous", "Rate of repeated duration n-grams that co-occur with multiple pitch-contour n-grams."),

    # Topline melodic descriptors (not asserted as ground-truth melody)
    FeatureSpec("melody_topline", "topline_mean_pitch", "continuous", "Mean MIDI pitch of the highest-onset top line."),
    FeatureSpec("melody_topline", "topline_pitch_range", "continuous", "Max-min MIDI pitch of the top line."),
    FeatureSpec("melody_topline", "topline_pitch_std", "continuous", "Standard deviation of top-line MIDI pitch."),
    FeatureSpec("melody_topline", "topline_high_register_ratio", "continuous", "Fraction of top-line notes >= MIDI 72."),
    FeatureSpec("melody_topline", "topline_low_register_ratio", "continuous", "Fraction of top-line notes < MIDI 60."),
    FeatureSpec("melody_topline", "topline_upward_motion_ratio", "continuous", "Fraction of positive intervals in consecutive top-line notes."),
    FeatureSpec("melody_topline", "topline_downward_motion_ratio", "continuous", "Fraction of negative intervals in consecutive top-line notes."),
    FeatureSpec("melody_topline", "topline_stepwise_motion_ratio", "continuous", "Fraction of intervals of 1 or 2 semitones."),
    FeatureSpec("melody_topline", "topline_leap_ratio", "continuous", "Fraction of intervals larger than 2 semitones."),
    FeatureSpec("melody_topline", "topline_interval_diversity", "continuous", "Entropy of top-line signed interval distribution."),
    FeatureSpec("melody_topline", "topline_contour_direction_change_rate", "continuous", "Rate of direction changes in the top-line contour."),
    FeatureSpec("melody_topline", "topline_repeated_pitch_ratio", "continuous", "Fraction of consecutive top-line intervals equal to zero."),

    # Harmony
    FeatureSpec("harmony", "chord_count", "count", "Number of chordified non-rest chord events from music21 chordify."),
    FeatureSpec("harmony", "chord_change_rate", "continuous", "Number of chord changes divided by duration seconds."),
    FeatureSpec("harmony", "harmonic_rhythm_per_second", "continuous", "Chordified chord events per second."),
    FeatureSpec("harmony", "chord_diversity", "continuous", "Unique chord labels divided by chord_count."),
    FeatureSpec("harmony", "major_chord_ratio", "continuous", "Duration-weighted ratio of major triad quality chord events."),
    FeatureSpec("harmony", "minor_chord_ratio", "continuous", "Duration-weighted ratio of minor triad quality chord events."),
    FeatureSpec("harmony", "diminished_chord_ratio", "continuous", "Duration-weighted ratio of diminished chord events."),
    FeatureSpec("harmony", "augmented_chord_ratio", "continuous", "Duration-weighted ratio of augmented chord events."),
    FeatureSpec("harmony", "seventh_chord_ratio", "continuous", "Duration-weighted ratio of chord events containing at least four pitch classes."),
    FeatureSpec("harmony", "dissonant_chord_ratio", "continuous", "Duration-weighted ratio of chordified events for which music21 Chord.isConsonant() is False."),
    FeatureSpec("harmony", "cadential_closure_score", "continuous", "Operational final-cadence score: 1 dominant-to-tonic, 0.5 final tonic, else 0."),

    # Texture
    FeatureSpec("texture", "track_count", "count", "Number of non-empty pitched instruments/tracks."),
    FeatureSpec("texture", "instrument_diversity_entropy", "continuous", "Entropy of pitched-note counts over instrument families."),
    FeatureSpec("texture", "polyphony_mean", "continuous", "Time-weighted mean number of simultaneous pitched notes."),
    FeatureSpec("texture", "polyphony_max", "count", "Maximum simultaneous pitched notes."),
    FeatureSpec("texture", "track_density_mean", "continuous", "Mean per-track pitched-note density."),
    FeatureSpec("texture", "track_density_std", "continuous", "Std of per-track pitched-note density."),
    FeatureSpec("texture", "register_separation", "continuous", "Range of per-track mean pitch across pitched tracks."),
    FeatureSpec("texture", "topline_dominance_score", "continuous", "Velocity-duration share of highest voice among simultaneously active pitched notes."),
    FeatureSpec("texture", "track_onset_synchrony", "continuous", "Fraction of pitched onsets shared by two or more tracks."),

    # Structure / pattern descriptors
    FeatureSpec("structure", "pitch_ngram_repetition_rate", "continuous", "Repeated pitch n-gram occurrence rate on top-line sequence."),
    FeatureSpec("structure", "rhythm_ngram_repetition_rate", "continuous", "Repeated duration n-gram occurrence rate on top-line sequence."),
    FeatureSpec("structure", "interval_rhythm_ngram_repetition_rate", "continuous", "Repeated transposition-invariant interval+duration n-gram occurrence rate."),
    FeatureSpec("structure", "motivic_pattern_count", "count", "Count of repeated interval+duration n-gram types; operational proxy, not human-labeled motif."),
    FeatureSpec("structure", "motivic_pattern_reuse_rate", "continuous", "Fraction of top-line n-gram occurrences belonging to repeated interval+duration patterns."),
    FeatureSpec("structure", "motivic_pattern_variation_rate", "continuous", "Repeated contour patterns occurring with multiple rhythm patterns, or vice versa."),
    FeatureSpec("structure", "bar_self_similarity", "continuous", "Mean pairwise cosine similarity between local pitch-class histograms."),
    FeatureSpec("structure", "section_contrast", "continuous", "Cosine distance between first-half and second-half pitch/rhythm summary vectors."),
    FeatureSpec("structure", "density_development_slope", "continuous", "Linear slope of note density over local windows."),
    FeatureSpec("structure", "pitch_development_slope", "continuous", "Linear slope of mean pitch over local windows."),
    FeatureSpec("structure", "velocity_development_slope", "continuous", "Linear slope of mean velocity over local windows."),
    FeatureSpec("structure", "development_slope_norm", "continuous", "Euclidean norm of density/pitch/velocity development slopes after scale normalization."),

    # Dynamics
    FeatureSpec("dynamics", "velocity_mean", "continuous", "Mean velocity of pitched notes."),
    FeatureSpec("dynamics", "velocity_std", "continuous", "Std of velocity of pitched notes."),
    FeatureSpec("dynamics", "velocity_range", "continuous", "Max-min velocity of pitched notes."),
    FeatureSpec("dynamics", "dynamic_contrast", "continuous", "90th minus 10th percentile velocity of pitched notes."),
    FeatureSpec("dynamics", "accent_strength", "continuous", "Mean velocity on strong beats minus weak beats."),

    # Instrument
    FeatureSpec("instrument", "num_instruments", "count", "Number of non-empty instruments/tracks."),
    FeatureSpec("instrument", "num_pitched_instruments", "count", "Number of non-empty non-drum instruments/tracks."),
    FeatureSpec("instrument", "num_drum_instruments", "count", "Number of non-empty drum instruments/tracks."),
    FeatureSpec("instrument", "instrument_family_entropy", "continuous", "Entropy over General MIDI instrument families weighted by note count."),
    FeatureSpec("instrument", "has_piano", "binary", "Presence of piano-family instrument."),
    FeatureSpec("instrument", "has_chromatic_percussion", "binary", "Presence of chromatic percussion family."),
    FeatureSpec("instrument", "has_organ", "binary", "Presence of organ family."),
    FeatureSpec("instrument", "has_guitar", "binary", "Presence of guitar family."),
    FeatureSpec("instrument", "has_bass", "binary", "Presence of bass family."),
    FeatureSpec("instrument", "has_strings", "binary", "Presence of strings family."),
    FeatureSpec("instrument", "has_ensemble", "binary", "Presence of ensemble family."),
    FeatureSpec("instrument", "has_brass", "binary", "Presence of brass family."),
    FeatureSpec("instrument", "has_reed", "binary", "Presence of reed family."),
    FeatureSpec("instrument", "has_pipe", "binary", "Presence of pipe family."),
    FeatureSpec("instrument", "has_synth_lead", "binary", "Presence of synth lead family."),
    FeatureSpec("instrument", "has_synth_pad", "binary", "Presence of synth pad family."),
    FeatureSpec("instrument", "has_synth_effects", "binary", "Presence of synth effects family."),
    FeatureSpec("instrument", "has_ethnic", "binary", "Presence of ethnic family."),
    FeatureSpec("instrument", "has_percussive", "binary", "Presence of pitched percussive family."),
    FeatureSpec("instrument", "has_sound_effects", "binary", "Presence of sound effects family."),
    FeatureSpec("instrument", "has_drums", "binary", "Presence of drum track."),
    FeatureSpec("instrument", "dominant_instrument_family", "categorical", "Most note-count-dominant GM family among pitched tracks."),

    # Drums
    FeatureSpec("drum", "has_drums", "binary", "Presence of drum notes."),
    FeatureSpec("drum", "drum_note_density", "continuous", "Drum-note count per second."),
    FeatureSpec("drum", "kick_density", "continuous", "Kick drum notes per second using GM drum map."),
    FeatureSpec("drum", "snare_density", "continuous", "Snare drum notes per second using GM drum map."),
    FeatureSpec("drum", "hihat_density", "continuous", "Hi-hat notes per second using GM drum map."),
    FeatureSpec("drum", "tom_density", "continuous", "Tom notes per second using GM drum map."),
    FeatureSpec("drum", "cymbal_density", "continuous", "Cymbal notes per second using GM drum map."),
    FeatureSpec("drum", "drum_entropy", "continuous", "Entropy over GM drum-note classes."),
    FeatureSpec("drum", "drum_syncopation_rate", "continuous", "Operational syncopation rate among drum onsets."),
    FeatureSpec("drum", "drum_pattern_repetition_rate", "continuous", "Repeated drum-class n-gram occurrence rate."),
    FeatureSpec("drum", "groove_regularity", "continuous", "Mean pairwise similarity between bar/window drum onset profiles."),
    FeatureSpec("drum", "drum_fill_rate", "continuous", "Fraction of local windows with drum density above mean+1std."),
]


def ordered_feature_names() -> List[str]:
    return [s.name for s in FEATURE_SPECS]


def feature_types() -> Dict[str, str]:
    return {s.name: s.dtype for s in FEATURE_SPECS}


def feature_categories() -> Dict[str, str]:
    return {s.name: s.category for s in FEATURE_SPECS}


def specs_by_category(category: str) -> List[FeatureSpec]:
    return [s for s in FEATURE_SPECS if s.category == category]


def spec_map() -> Dict[str, FeatureSpec]:
    return {s.name: s for s in FEATURE_SPECS}
