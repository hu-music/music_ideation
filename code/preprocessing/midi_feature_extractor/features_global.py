from __future__ import annotations

from .common import Context
from .io import nonempty_instruments
from .utils import safe_div


def extract_global(ctx: Context) -> dict:
    nonempty = nonempty_instruments(ctx.pm)
    pitched_tracks = [i for i in nonempty if not i.is_drum]
    drum_tracks = [i for i in nonempty if i.is_drum]
    return {
        "duration_sec": float(ctx.duration),
        "num_tracks_total": int(len(nonempty)),
        "num_tracks_pitched": int(len(pitched_tracks)),
        "num_tracks_drum": int(len(drum_tracks)),
        "num_notes_total": int(len(ctx.all_notes)),
        "num_notes_pitched": int(len(ctx.pitched_notes)),
        "notes_per_second_pitched": safe_div(len(ctx.pitched_notes), ctx.duration),
        "active_track_ratio": safe_div(len(nonempty), len(ctx.pm.instruments)),
    }
