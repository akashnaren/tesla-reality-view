"""Robust epipolar inliers between two sets of matched image points."""

import cv2 as cv
import numpy as np


def epipolar_inliers(a, b, px, confidence, iterations):
    """Boolean inlier mask, or None without a model that at least 9 matches support."""
    try:
        _, mask = cv.findFundamentalMat(a, b, cv.USAC_MAGSAC, px, confidence, iterations)
    except cv.error as e:
        # OpenCV 4.10 raises this, instead of returning no model, on some degenerate matches.
        if "!model.empty()" not in str(e):
            raise
        return None
    if mask is None or mask.sum() < 9:
        return None
    return np.ravel(mask).astype(bool)
