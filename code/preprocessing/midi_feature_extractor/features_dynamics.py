from __future__ import annotations

import numpy as np

from .common import Context, unique_onsets
from .utils import metrical_strength_16th


def extract_dynamics(ctx: Context) -> dict:
    notes = ctx.pitched_notes
    if not notes:
        return {
            "velocity_mean": 0.0,
            "velocity_std": 0.0,
            "velocity_range": 0.0,
            "dynamic_contrast": 0.0,
            "accent_strength": 0.0,
        }
    vel = np.asarray([n.velocity for n in notes], dtype=float)
    strong = []
    weak = []
    for n in notes:
        s = metrical_strength_16th(n.start, ctx.beats)
        if s >= 0.75:
            strong.append(n.velocity)
        elif s <= 0.25:
            weak.append(n.velocity)
    accent = (float(np.mean(strong)) if strong else 0.0) - (float(np.mean(weak)) if weak else 0.0)
    return {
        "velocity_mean": float(np.mean(vel)),
        "velocity_std": float(np.std(vel)),
        "velocity_range": float(np.max(vel) - np.min(vel)),
        "dynamic_contrast": float(np.percentile(vel, 90) - np.percentile(vel, 10)),
        "accent_strength": accent,
    }
