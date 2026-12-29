"""Road-frame lane-line consensus across atlas strip seams.

Night asphalt has little texture, so pairwise LK can leave a residual sideways
step where one strip meets the next. This measures lane ridges in the overlap,
expresses the disagreement as along-track and lateral metres, and returns a
small lateral lock when the ridges agree. Along-track slides and large jumps
are rejected so dashed paint stays with the strip that owns it.
"""

import cv2 as cv
import numpy as np

CELL = 0.04  # metres per coarse-canvas pixel
MAX_LATERAL_M = 0.16
RIDGE_AGREE_M = 0.05
MATCH_M = 0.70
MIN_LATERAL_M = 0.012
MAX_ALONG_M = 0.06
MIN_RIDGE_PX = 10
PAINT_GRAY = 118
NIGHT_PAINT_GRAY = 92
NIGHT_PAINT_GRAD = 4


def paint_mask(rgb, valid=None):
    """Lane paint. Night ridges often sit below the daytime gray cut."""
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY) if rgb.ndim == 3 else rgb
    grad = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((3, 3), "B"))
    bright = (gray > PAINT_GRAY) & (grad >= 8)
    sample = gray[valid.astype(bool)] if valid is not None and np.asarray(valid).any() else gray
    floor = float(np.percentile(sample, 60)) if sample.size else 0.0
    night = (gray > max(NIGHT_PAINT_GRAY, floor + 28.0)) & (grad >= NIGHT_PAINT_GRAD)
    paint = bright | night
    if valid is not None:
        paint &= valid.astype(bool)
    return paint


def _clusters(laterals):
    """Split lateral samples into a left ridge and a right ridge when both exist."""
    values = np.asarray(laterals, float)
    if len(values) < MIN_RIDGE_PX:
        return []
    order = np.sort(values)
    gap = np.diff(order)
    if len(gap) and gap.max() > 0.45:
        cut = int(np.argmax(gap)) + 1
        left, right = order[:cut], order[cut:]
        if len(left) >= MIN_RIDGE_PX and len(right) >= MIN_RIDGE_PX:
            return [left, right]
    return [order]


def ridge_laterals(rgb, valid, origin, cell, along_axis, left_axis):
    """Paint-pixel laterals in metres, plus along-track metres, in the road frame."""
    paint = paint_mask(rgb, valid)
    ys, xs = np.nonzero(paint)
    if len(xs) < MIN_RIDGE_PX:
        return np.zeros((0, 2), np.float32)
    xy = np.asarray(origin, float) + (np.stack((xs, ys), -1) + 0.5) * cell
    along = xy @ np.asarray(along_axis, float)
    lateral = xy @ np.asarray(left_axis, float)
    return np.stack((along, lateral), -1).astype(np.float32)


def _center(group):
    """Ridge centre. The median ignores a one-sided edge sample."""
    return float(np.median(group))


def _median_shift(old_ridges, new_ridges):
    """Median lateral disagreement of matching ridges, or None."""
    if len(old_ridges) == 0 or len(new_ridges) == 0:
        return None
    old_groups = _clusters(old_ridges[:, 1])
    new_groups = _clusters(new_ridges[:, 1])
    if not old_groups or not new_groups:
        return None
    unused = list(old_groups)
    deltas = []
    alongs = []
    for group in sorted(new_groups, key=_center):
        if not unused:
            break
        target = min(unused, key=lambda g: abs(_center(g) - _center(group)))
        if abs(_center(target) - _center(group)) > MATCH_M:
            continue
        unused.pop(next(i for i, group in enumerate(unused) if group is target))
        deltas.append(_center(target) - _center(group))
    if not deltas:
        return None
    return float(np.median(deltas)), deltas


def overlap_shift(old, rgb, valid, origin, cell=CELL, along_axis=(0.0, 1.0), left_axis=(1.0, 0.0)):
    """Lateral lock of `rgb` onto `old` in the road frame.

    Returns (dx, dy, stats) in canvas pixels. dx/dy are world-axis translation of
    the new strip. A rejected lock returns zeros.
    """
    stats = dict(applied=False, lateral_m=0.0, along_m=0.0, ridges=0)
    if valid is None or int(np.asarray(valid).sum()) < 80:
        return 0.0, 0.0, stats
    old_r = ridge_laterals(old, valid, origin, cell, along_axis, left_axis)
    new_r = ridge_laterals(rgb, valid, origin, cell, along_axis, left_axis)
    matched = _median_shift(old_r, new_r)
    if matched is None:
        stats["reason"] = "no ridges"
        return 0.0, 0.0, stats
    lateral, deltas = matched
    stats["ridges"] = len(deltas)
    stats["lateral_m"] = round(lateral, 4)
    if len(deltas) >= 2 and max(deltas) - min(deltas) > RIDGE_AGREE_M:
        stats["reason"] = "ridges disagree"
        stats["delta_span_m"] = round(max(deltas) - min(deltas), 4)
        return 0.0, 0.0, stats
    along = 0.0
    if len(old_r) and len(new_r):
        along = float(np.median(old_r[:, 0]) - np.median(new_r[:, 0]))
    stats["along_m"] = round(along, 4)
    if abs(lateral) < MIN_LATERAL_M:
        stats["reason"] = "lateral below gate"
        return 0.0, 0.0, stats
    if abs(lateral) > MAX_LATERAL_M:
        stats["reason"] = "lateral above gate"
        return 0.0, 0.0, stats
    # A partial dash moves the paint median along the road even when the line
    # itself has not slid. Reject only a clear along-track slide.
    if abs(along) > MAX_ALONG_M and abs(along) > abs(lateral) + 0.04:
        stats["reason"] = "along-track disagreement"
        return 0.0, 0.0, stats
    left = np.asarray(left_axis, float)
    left /= max(float(np.linalg.norm(left)), 1e-6)
    shift_m = left * lateral
    stats["applied"] = True
    return float(shift_m[0] / cell), float(shift_m[1] / cell), stats


def compose_translation(A, dx, dy):
    """Add a canvas-pixel translation to an affine lock."""
    out = np.array(A, np.float32, copy=True)
    out[:, 2] += (dx, dy)
    return out


def residual_cm(old, rgb, valid, cell=CELL):
    """Median paint-to-paint distance after a candidate lock, in centimetres."""
    a = paint_mask(old, valid)
    b = paint_mask(rgb, valid)
    if a.sum() < MIN_RIDGE_PX or b.sum() < MIN_RIDGE_PX:
        return None
    dist = cv.distanceTransform((~a).astype(np.uint8), cv.DIST_L2, 5)
    return float(np.median(dist[b]) * cell * 100.0)


def road_axes_from_heading(heading_xy):
    """Unit along-track and left axes from a world-frame heading."""
    along = np.asarray(heading_xy, float)
    n = float(np.linalg.norm(along))
    if n < 1e-6:
        along = np.array([0.0, 1.0])
    else:
        along = along / n
    left = np.array([-along[1], along[0]])
    return along, left
