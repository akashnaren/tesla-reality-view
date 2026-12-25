"""Brightness of the recorded sky, for scenes published without a sky panorama.

The viewer tells a night recording from a day one by its sky. The preview tier has no sky.jpg, so its map.json
carries this number instead (`sky_luma`, 0..1 display luminance). The splat colours cannot stand in for it:
exposure matching lifts a headlit road close to an overcast day's.
"""

from pathlib import Path

import cv2 as cv
import numpy as np

MIN_PIXELS = 500  # of eroded sky in a frame
MIN_FRAMES = 5
PER_CAMERA = 40


def sky_luma(root="."):
    """Median over frames of each frame's median sky luminance; None when too little sky was seen."""
    root = Path(root)
    values = []
    for cam in sorted(p for p in (root / "masks/sky").glob("*") if p.is_dir()):
        masks = sorted(cam.glob("*.png"))
        for p in masks[:: max(1, len(masks) // PER_CAMERA)]:
            mask = cv.imread(str(p), 0)
            image = cv.imread(str(root / "data/drive/frames" / cam.name / (p.stem + ".jpg")))
            if mask is None or image is None:
                continue
            sky = cv.erode(mask, np.ones((9, 9), "uint8"), borderValue=0) > 0
            if sky.sum() < MIN_PIXELS:
                continue
            image = cv.resize(image, mask.shape[::-1], interpolation=cv.INTER_AREA)
            # the median leaves out street lamps and headlight glare
            values.append(float(np.median(image[sky] @ [0.0722, 0.7152, 0.2126])) / 255)
    return round(float(np.median(values)), 4) if len(values) >= MIN_FRAMES else None
