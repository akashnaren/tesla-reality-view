"""Robust epipolar inliers between two sets of matched image points."""

import hashlib
import threading

import cv2 as cv
import numpy as np

# OpenCV's USAC/MAGSAC sampler draws from the process-wide RNG. Seed and solve
# under one lock so concurrent pair matches cannot interleave those draws.
_RNG = threading.Lock()


def pair_seed(*parts):
    """31-bit seed derived only from the given pair identifiers."""
    digest = hashlib.sha256(repr(tuple(parts)).encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF or 1


def epipolar_inliers(a, b, px, confidence, iterations, seed=None):
    """Boolean inlier mask, or None without a model that at least 9 matches support."""
    try:
        with _RNG:
            if seed is not None:
                cv.setRNGSeed(int(seed))
            _, mask = cv.findFundamentalMat(
                a, b, cv.USAC_MAGSAC, px, confidence, iterations
            )
    except cv.error as e:
        # OpenCV 4.10 raises this, instead of returning no model, on some degenerate matches.
        if "!model.empty()" not in str(e):
            raise
        return None
    if mask is None or mask.sum() < 9:
        return None
    return np.ravel(mask).astype(bool)
