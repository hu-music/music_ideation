from __future__ import annotations

from collections import Counter

from .common import Context, per_track_notes
from .instrument_maps import GM_FAMILIES, program_to_family
from .io import nonempty_instruments
from .utils import entropy_from_counts


def extract_instrument(ctx: Context) -> dict:
    nonempty = nonempty_instruments(ctx.pm)
    pitched = [inst for inst in nonempty if not inst.is_drum]
    drums = [inst for inst in nonempty if inst.is_drum]
    family_counts = Counter()
    for inst in pitched:
        fam = program_to_family(inst.program)
        family_counts[fam] += len(inst.notes)
    out = {
        "num_instruments": int(len(nonempty)),
        "num_pitched_instruments": int(len(pitched)),
        "num_drum_instruments": int(len(drums)),
        "instrument_family_entropy": entropy_from_counts(family_counts.values()),
        "has_drums": 1 if len(drums) > 0 else 0,
        "dominant_instrument_family": "none",
    }
    for fam in GM_FAMILIES:
        out[f"has_{fam}"] = 1 if family_counts.get(fam, 0) > 0 else 0
    if family_counts:
        out["dominant_instrument_family"] = family_counts.most_common(1)[0][0]
    return out
