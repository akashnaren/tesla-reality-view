"""Road height and cross-slope in the solver's frame, from the road each camera sees beside and behind the car."""

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from features import CAMS, DATA, NC, OUT

HEIGHTS = np.linspace(-0.6, 0.9, 76)
# Camera, then x and y range of a road strip in metres: near enough for parallax, on both sides of the car.
STRIPS = [
    ("front", 6, 14, 0.6, 2.6),
    ("front", 6, 14, -2.6, -0.6),
    ("back", -8, -3, 0.5, 2.2),
    ("back", -8, -3, -2.2, -0.5),
    ("left_repeater", -6, 0, 1.6, 2.6),
    ("right_repeater", -6, 0, -2.6, -1.6),
]
MIN_PAIRS = 20


def view(scene, poses, k, c, X):
    """Pixels of world points X in camera c at frame k, with the rolling shutter row found by iteration."""
    R, T = poses[0][NC * k + c], poses[1][NC * k + c]
    p = scene.cam[c]
    row = np.zeros(len(X))
    for _ in range(2):
        D = X - T
        D[:, :2] -= row[:, None] * scene.base[k, 3:5]
        co, si = np.cos(row * scene.base[k, 5]), np.sin(row * scene.base[k, 5])
        D = np.column_stack((co * D[:, 0] + si * D[:, 1], -si * D[:, 0] + co * D[:, 1], D[:, 2])) @ R
        rho = np.linalg.norm(D[:, :2], axis=1)
        th = np.arctan2(rho, D[:, 2])
        uv = D[:, :2] * (th * (1 + th**2 * (p[4] + th**2 * p[5])) / rho)[:, None] * p[:2] + p[2:4]
        row = (uv[:, 1] / scene.sizes[c, 1] - 0.5) * p[15]
    return (uv - 0.5).astype("f")


def strip_heights(scene, poses, ego, origin, strip):
    name, x0, x1, y0, y1 = strip
    c = CAMS.index(name)
    x, y = np.meshgrid(np.linspace(x0, x1, 48), np.linspace(y0, y1, 24))
    G = np.stack(np.broadcast_arrays(x[None], y[None], HEIGHTS[:, None, None]), -1).reshape(-1, 3)
    mask = cv.imread(str(OUT / "masks" / f"{name}.png"), 0)
    cache = {}

    def image(k):
        if k not in cache:
            a = cv.imread(str(DATA / "frames" / name / f"{scene.fr[k]['ns'][c]:06d}.jpg"), 0).astype("f")
            b = cv.GaussianBlur(a, (0, 0), 1.0) - cv.GaussianBlur(a, (0, 0), 6)
            cache[k] = np.clip(b / np.sqrt(np.maximum(4, cv.GaussianBlur(b * b, (0, 0), 10))), -3, 3)
        return cache[k]

    def sample(k, X):
        uv = view(scene, poses, k, c, X).reshape(len(HEIGHTS), -1, 2)
        return cv.remap(image(k), uv, None, cv.INTER_LINEAR), cv.remap(mask, uv, None, cv.INTER_NEAREST) > 0

    found = []
    ix = np.flatnonzero(scene.valid)
    for i, a in enumerate(ix):
        cache.pop(a - 6, None)
        later = (b for b in ix[i + 1 :] if scene.fr[a]["seg"] == scene.fr[b]["seg"])
        b = next((b for b in later if 1.2 < np.linalg.norm(origin[a] - origin[b]) < 3.5), None)
        if b is None:
            continue
        X = G @ ego[a].T + origin[a]
        (u, mu), (v, mv) = sample(a, X), sample(b, X)
        ok = (mu & mv).all(0)
        if ok.sum() < 250:
            continue
        u, v = u[:, ok], v[:, ok]
        u, v = u - u.mean(1, keepdims=True), v - v.mean(1, keepdims=True)
        ncc = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
        j = int(ncc.argmax())
        if ncc[j] > 0.3 and ncc[j] - np.percentile(ncc, 30) > 0.2 and 3 < j < len(HEIGHTS) - 3:
            found.append(HEIGHTS[j])
    return found


def fit_plane(scene):
    ego = Rot.from_euler("z", scene.base[:, 2:3]).as_matrix() @ Rot.from_rotvec(scene.dtfr[:, :3]).as_matrix()
    origin = np.pad(scene.base[:, :2], ((0, 0), (0, 1))) + scene.dtfr[:, 3:]
    poses = scene.poses()
    rows = []
    for strip in STRIPS:
        z = strip_heights(scene, poses, ego, origin, strip)
        if len(z) >= MIN_PAIRS:
            rows.append(dict(camera=strip[0], y=(strip[3] + strip[4]) / 2, height=float(np.median(z)), pairs=len(z)))
    y, z = np.array([r["y"] for r in rows]), np.array([r["height"] for r in rows])
    total = int(scene.valid.sum())
    result = dict(height=0.0, cross_slope=0.0, measured=False, strips=rows, quantiles=[0.0, 0.0])
    result.update(accepted=sum(r["pairs"] for r in rows), total=total * len(STRIPS))
    if len(rows) >= 3 and y.min() < 0 < y.max():
        slope, height = np.polyfit(y, z, 1)
        spread = float(np.sqrt(np.mean((z - height - slope * y) ** 2)))
        if spread < 0.12:
            result.update(height=float(height), cross_slope=float(slope), measured=True, spread_cm=100 * spread)
            result["quantiles"] = [float(height - spread), float(height + spread)]
    return result
