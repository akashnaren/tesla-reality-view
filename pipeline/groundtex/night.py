"""Night detection and GT_FLATFIELD gating for the ground atlas.

Explicit GT_FLATFIELD=0 or GT_FLATFIELD=1 always wins. Otherwise the flat field
turns on only when sampled front frames are dark enough to be a night recording.
"""

import os
from pathlib import Path

import cv2 as cv
import numpy as np

NIGHT_MEDIAN = 78


def recording_is_night(frames_root="data/drive/frames", cam="front", samples=12):
    folder = Path(frames_root) / cam
    files = sorted(folder.glob("*.jpg"))
    if not files:
        return False
    pick = np.linspace(0, len(files) - 1, min(samples, len(files))).astype(int)
    medians = []
    for i in pick:
        im = cv.imread(str(files[i]), cv.IMREAD_GRAYSCALE)
        if im is None:
            continue
        medians.append(float(np.median(im)))
    if not medians:
        return False
    return float(np.median(medians)) < NIGHT_MEDIAN


def flatfield_enabled(night=None, frames_root="data/drive/frames"):
    flag = os.environ.get("GT_FLATFIELD")
    if flag == "0":
        return False
    if flag == "1":
        return True
    if night is None:
        night = recording_is_night(frames_root)
    return bool(night)


def apply_flatfield_env(frames_root="data/drive/frames"):
    """Write the resolved 0/1 flag into the process environment and return it."""
    enabled = flatfield_enabled(frames_root=frames_root)
    os.environ["GT_FLATFIELD"] = "1" if enabled else "0"
    return enabled
