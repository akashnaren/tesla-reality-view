"""Data-free check of epipolar.py: python -m pipeline.common.epipolar_selftest"""

import cv2 as cv
import numpy as np

from .epipolar import epipolar_inliers

SETTINGS = (3, 0.996, 650)


def degenerate(seed):
    """Unrelated points whose matches all land on three spots."""
    r = np.random.default_rng(seed)
    n = 9 + seed % 12
    a, spots = r.random((n, 2)) * 1200, r.random((3, 2)) * 900
    return a.astype("f"), spots[r.integers(0, 3, n)].astype("f")


def two_views(count=60):
    """One rigid scene seen from two places."""
    p = np.random.default_rng(1).uniform([-4, -2, 6], [4, 2, 20], (count, 3))
    view = lambda q: (600 * q[:, :2] / q[:, 2:] + [640, 480]).astype("f")
    return view(p), view(p + [0.4, 0.1, -1.0])


def main():
    cv.setNumThreads(1)
    raised = 0
    for seed in range(300):
        a, b = degenerate(seed)
        try:
            cv.findFundamentalMat(a, b, cv.USAC_MAGSAC, *SETTINGS)
        except cv.error:
            raised += 1
            assert epipolar_inliers(a, b, *SETTINGS) is None
        else:
            epipolar_inliers(a, b, *SETTINGS)
    good = epipolar_inliers(*two_views(), *SETTINGS)
    assert good is not None and good.dtype == bool and good.mean() > 0.9
    print(f"PASS ({raised} of 300 degenerate sets made OpenCV raise)")


if __name__ == "__main__":
    main()
