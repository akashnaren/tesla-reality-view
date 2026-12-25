"""Time blocks whose photographs must not reach the published ground, so they can score it.

RS_HOLDOUT="period:length:phase" holds out frame times with (t - phase) mod period < length, for every camera
at once. Poses, masks and the rig still use those frames: this measures appearance and surface geometry, not
pose generalisation. Unset (the default) holds out nothing.
"""

import os
import numpy as np


def parse(spec=None):
    spec = os.getenv("RS_HOLDOUT", "") if spec is None else spec
    if not spec:
        return None
    period, length, phase = map(float, spec.split(":"))
    if not 0 < length < period:
        raise ValueError(f"RS_HOLDOUT wants period:length:phase with 0 < length < period, got {spec!r}")
    return period, length, phase


def held(t, spec=None, margin=0.0):
    """True inside a held-out block, widened by `margin` seconds on both sides."""
    block = parse(spec)
    t = np.asarray(t, float)
    if block is None:
        return np.zeros(t.shape, bool)
    period, length, phase = block
    return np.mod(t - phase + margin, period) < length + 2 * margin
