from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict

from .common import Context, get_beats
from .features_drum import extract_drum
from .features_dynamics import extract_dynamics
from .features_global import extract_global
from .features_harmony import extract_harmony
from .features_instrument import extract_instrument
from .features_rhythm import extract_rhythm
from .features_structure import extract_structure
from .features_texture import extract_texture
from .features_tonality import extract_tonality
from .features_topline import extract_topline
from .io import collect_notes, load_pretty_midi, parse_music21_non_drum
from .schema import FEATURE_SPECS
from .utils import beat_unit_converter


# Absolute length/size descriptors are useful for audit tables, but excluded
# from the default numeric vector because generated clips and full songs can
# differ mainly in duration. Keep normalized rates/ratios instead.
DEFAULT_EXCLUDED_NUMERIC_KEYS = {
    "global__duration_sec",
    "global__num_tracks_total",
    "global__num_tracks_pitched",
    "global__num_tracks_drum",
    "global__num_notes_total",
    "global__num_notes_pitched",
    "harmony__chord_count",
    "structure__motivic_pattern_count",
}


def _key(spec) -> str:
    """Unique flat feature key.

    Feature names are not globally unique across categories, e.g.
    instrument.has_drums and drum.has_drums. Using category__feature prevents
    silent overwriting and makes len(features) match the schema length.
    """
    return f"{spec.category}__{spec.name}"


def _build_context(midi_path: str, parse_music21: bool = True) -> Context:
    pm = load_pretty_midi(midi_path)
    duration = float(pm.get_end_time())
    beats = get_beats(pm)
    beat_duration = beat_unit_converter(beats)
    all_notes = collect_notes(pm, include_drums=True)
    pitched_notes = collect_notes(pm, include_drums=False)
    drum_notes = collect_notes(pm, include_drums=True, drums_only=True)
    score = None
    if parse_music21 and pitched_notes:
        try:
            score = parse_music21_non_drum(pm)
        except Exception:
            score = None
    return Context(
        pm=pm,
        midi_path=str(midi_path),
        duration=duration,
        beats=beats,
        beat_duration=beat_duration,
        all_notes=all_notes,
        pitched_notes=pitched_notes,
        drum_notes=drum_notes,
        music21_score=score,
    )


def _encode_numeric(
    features: OrderedDict,
    include_length_dependent: bool = False,
) -> tuple[list[float], list[str]]:
    """Return a numeric vector for modeling.

    Categorical values are excluded by default and should be one-hot encoded
    with a dataset-level encoder if needed. Absolute length/size descriptors
    are also excluded by default; use normalized rates/ratios instead.
    """
    values: list[float] = []
    names: list[str] = []
    for key, item in features.items():
        dtype = item["type"]
        value = item["value"]
        if dtype in {"continuous", "count", "binary"}:
            if (not include_length_dependent) and key in DEFAULT_EXCLUDED_NUMERIC_KEYS:
                continue
            try:
                v = float(value)
                if math.isnan(v) or math.isinf(v):
                    v = 0.0
            except Exception:
                v = 0.0
            values.append(v)
            names.append(key)
    return values, names


def feature_extraction(
    midi_path: str,
    return_dataframe: bool = True,
    parse_music21: bool = True,
    include_length_dependent: bool = False,
) -> Dict[str, Any]:
    """Extract ordered, single-piece MIDI features.

    Parameters
    ----------
    midi_path:
        Path to a .mid/.midi file. Multi-track files are supported.
    return_dataframe:
        If True, include a pandas DataFrame with columns
        [unique_feature, category, feature, type, value, description].
    parse_music21:
        If True, use music21 for key/chordified harmony. Set False only for fast
        ablations; tonality and harmony features that require music21 will become
        conservative defaults.
    include_length_dependent:
        If False (default), numeric_vector excludes absolute duration/count
        descriptors such as duration_sec and num_notes_total. They remain
        available in dataframe/features for auditing.

    Returns
    -------
    dict with:
        features: OrderedDict keyed by unique category__feature names in schema
            order; each item contains category, feature, type, value, description.
        features_by_category: nested OrderedDict[category][feature].
        numeric_vector: continuous/count/binary values in schema order;
            categorical excluded; absolute length/count descriptors excluded
            unless include_length_dependent=True.
        numeric_feature_names: unique category__feature names for numeric_vector.
        dataframe: optional ordered feature table.
    """
    ctx = _build_context(midi_path, parse_music21=parse_music21)
    blocks = [
        extract_global(ctx),
        extract_tonality(ctx),
        extract_rhythm(ctx),
        extract_topline(ctx),
        extract_harmony(ctx),
        extract_texture(ctx),
        extract_structure(ctx),
        extract_dynamics(ctx),
        extract_instrument(ctx),
        extract_drum(ctx),
    ]

    # Keep category blocks separate so duplicate feature names across categories
    # do not overwrite each other (e.g., instrument.has_drums vs drum.has_drums).
    raw_by_category = {
        "global": blocks[0],
        "tonality": blocks[1],
        "rhythm": blocks[2],
        "melody_topline": blocks[3],
        "harmony": blocks[4],
        "texture": blocks[5],
        "structure": blocks[6],
        "dynamics": blocks[7],
        "instrument": blocks[8],
        "drum": blocks[9],
    }

    ordered = OrderedDict()
    nested = OrderedDict()
    for spec in FEATURE_SPECS:
        value = raw_by_category.get(spec.category, {}).get(
            spec.name, "unknown" if spec.dtype == "categorical" else 0.0
        )
        key = _key(spec)
        item = {
            "category": spec.category,
            "feature": spec.name,
            "type": spec.dtype,
            "value": value,
            "description": spec.description,
        }
        ordered[key] = item
        nested.setdefault(spec.category, OrderedDict())[spec.name] = item

    numeric_vector, numeric_feature_names = _encode_numeric(
        ordered, include_length_dependent=include_length_dependent
    )
    result: Dict[str, Any] = {
        "features": ordered,
        "features_by_category": nested,
        "numeric_vector": numeric_vector,
        "numeric_feature_names": numeric_feature_names,
        "excluded_numeric_feature_names": sorted(DEFAULT_EXCLUDED_NUMERIC_KEYS)
        if not include_length_dependent
        else [],
        "schema": FEATURE_SPECS,
    }
    if return_dataframe:
        import pandas as pd

        result["dataframe"] = pd.DataFrame(list(ordered.values()))
        result["dataframe"].insert(0, "unique_feature", list(ordered.keys()))
    return result
