"""Calibrate a short four-camera drive from its own clips, or say why it cannot.

The long-drive path (run.sh) samples fixed times of one six-camera recording. This one picks frames from the
telemetry, keeps the last stretch of road out of the fit, scores every camera on that stretch, and only then
accepts the rig. If any camera lacks evidence the caller gets an installed rig or the nominal HW3 rig instead.

    RS=<workspace with data/drive> python pipeline/calib/short.py
"""

import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from align import align
from evidence import SCALE_LIMIT_PCT, confidence, describe, odometer, score
from features import CAMS, DATA, NC, OUT, W, extract, masks, match
from road_plane import fit_plane
from solve import B, F_PRIOR, POS, Scene

SPACING_M = 0.95
MAX_FIT_FRAMES = 200
MAX_WINDOW_M = 125
HELD_M = 18.0
MIN_FIT_M = 80.0
MIN_TURN_DEG = 15.0
MIN_FEATURES = 20
MAX_AXLE_SHIFT_CM = 30.0
# Mount tolerances of the HW3 housings (x, y, z in metres): lenses on the centreline, repeaters mirrored.
MOUNT_SIGMA = {"front": (0.10, 0.02, 0.06), "back": (0.10, 0.02, 0.06)}
MOUNT_SIGMA_SIDE = (0.10, 0.04, 0.06)
# Aim (rad), principal point (px), k1, k2. A lens that sees little can trade these against each other and settle
# tens of degrees away, so the first pass finds the focal lengths with them nearly fixed and later passes free them.
LENS_SIGMA = dict(first=(0.05, 6, 0.03, 0.01), later=(0.08, 20, 0.10, 0.05))
HELD_LENS = 0.02
SOLVER_ERRORS = (ValueError, IndexError, np.linalg.LinAlgError, cv.error, subprocess.CalledProcessError)


class WeakEvidence(ValueError):
    """The clips cannot support a calibration. Not a verdict on the car's hardware."""


def moving_spans(t, speed):
    moving = speed > 0.5
    cut = np.flatnonzero((moving[1:] != moving[:-1]) | (np.diff(t) > 0.5)) + 1
    edges = np.r_[0, cut, len(t)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if moving[a] and b - a > 5]


def plan(t, xy, yaw, speed, hold="end"):
    """Windows of the timeline as (first, last, segment). The highest segment is held out of the fit."""
    odo = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    spans = [(a, b - 1) for a, b in moving_spans(t, speed)]
    order = spans[::-1] if hold == "end" else spans
    held = None
    for a, b in order:
        if odo[b] - odo[a] < HELD_M:
            continue
        if hold == "end":
            held = (int(np.searchsorted(odo, odo[b] - HELD_M, "right")) - 1, b)
        else:
            held = (a, int(np.searchsorted(odo, odo[a] + HELD_M)))
        break
    if held is None:
        raise WeakEvidence(f"no {HELD_M:.0f} m of continuous driving to check a calibration on")
    # A shutter gap on each side, so no frame or its neighbour serves both purposes.
    guard = lambda i, side: int(np.clip(np.searchsorted(t, t[i] + 0.1 * side), 0, len(t) - 1))
    fit = []
    for a, b in spans:
        parts = [(a, b)]
        if held[0] >= a and held[1] <= b:
            parts = [(a, guard(held[0], -1)), (guard(held[1], 1), b)]
        for lo, hi in parts:
            length = odo[hi] - odo[lo] if hi > lo else 0
            if length < 12:
                continue
            n = int(np.ceil(length / MAX_WINDOW_M))
            at = np.searchsorted(odo, np.linspace(odo[lo], odo[hi], n + 1)).clip(lo, hi)
            fit += list(zip(at[:-1], at[1:]))
    turn = lambda w: float(np.degrees(np.ptp(np.unwrap(yaw[w[0] : w[1] + 1]))))
    # Turns separate the axle position and the side lenses' yaw from straight-line motion.
    chosen, length = [], 0.0
    for w in sorted(fit, key=turn, reverse=True):
        if length < MAX_FIT_FRAMES * SPACING_M:
            chosen.append(w)
            length += odo[w[1]] - odo[w[0]]
    turned = sum(turn(w) for w in chosen)
    if length < MIN_FIT_M or turned < MIN_TURN_DEG:
        raise WeakEvidence(
            f"{length:.0f} m of driving with {turned:.0f} degrees of turning is left for the fit; "
            f"it needs {MIN_FIT_M:.0f} m and {MIN_TURN_DEG:.0f} degrees"
        )
    return [(int(a), int(b), s) for s, (a, b) in enumerate([*sorted(chosen), held])]


def select(hold="end"):
    tl = np.load(DATA / "timeline.npz")
    t, yaw = tl["t"], tl["yaw"]
    xy = np.c_[tl["x"], tl["y"]]
    rows = [json.loads((DATA / "cams" / f"{c}.json").read_text()) for c in CAMS]
    shutters = [np.array([r["t"] for r in rr]) for rr in rows]
    windows = plan(t, xy, yaw, tl["speed"], hold)
    odo = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    length = sum(odo[b] - odo[a] for a, b, _ in windows[:-1])
    fit_spacing = max(SPACING_M, length / MAX_FIT_FRAMES)
    frames = []
    for a, b, seg in windows:
        spacing = SPACING_M if seg == windows[-1][2] else fit_spacing
        last = -np.inf
        for i in range(a, b + 1):
            if odo[i] - last < spacing:
                continue
            ids = [int(np.argmin(abs(s - t[i]))) for s in shutters]
            dt = [float(s[j] - t[i]) for s, j in zip(shutters, ids)]
            if max(map(abs, dt)) > 0.02:
                continue
            ns = [r[j]["n"] for r, j in zip(rows, ids)]
            frames.append(dict(t=float(t[i]), seg=seg, xy=xy[i].tolist(), yaw=float(yaw[i]), ns=ns, dt=dt))
            last = odo[i]
    count = np.bincount([f["seg"] for f in frames], minlength=windows[-1][2] + 1)
    if count[-1] < 10 or count[:-1].sum() < 60:
        raise WeakEvidence(
            f"only {count[:-1].sum()} fit and {count[-1]} held-out moments where all cameras fired together"
        )
    W.mkdir(parents=True, exist_ok=True)
    (W / "frames.json").write_text(json.dumps(frames))
    return frames


class ShortScene(Scene):
    """The joint solve, starting from generic lenses and a compass heading that lags the car in turns."""

    pose_sigma = (0.035, 0.035, 0.05, 0.4, 0.4, 0.45)

    def restart(self, start=None):
        """Back to generic lenses, keeping only the focal lengths `start` found."""
        f = np.array(F_PRIOR if start is None else start[:, 0], float)
        self.prior[:, 0] = self.prior[:, 1] = f
        self.sig[:, :2] = f[:, None] * (0.35 if start is None else 0.10)
        if start is not None:
            self.sig[:, 11:14] = [MOUNT_SIGMA.get(c, MOUNT_SIGMA_SIDE) for c in CAMS]
        aim, centre, k1, k2 = LENS_SIGMA["first" if start is None else "later"]
        self.sig[:, 8:11], self.sig[:, 2:4], self.sig[:, 4], self.sig[:, 5] = aim, centre, k1, k2
        self.cam = self.prior.copy()
        self.dtfr[:] = 0

    def redrive(self):
        """Drive the path again: distance from the odometer, heading from the images instead of the compass."""
        seg = np.array([f["seg"] for f in self.fr])
        t = np.array([f["t"] for f in self.fr])
        tl = np.load(DATA / "timeline.npz")
        odo = np.interp(t, tl["t"], odometer(tl))
        for k in np.unique(seg[self.valid]):
            ix = np.flatnonzero(self.valid & (seg == k))
            yaw = self.base[ix, 2] + self.dtfr[ix, 2]
            mid = (yaw[1:] + yaw[:-1]) / 2
            step = np.diff(odo[ix])[:, None] * np.column_stack((np.cos(mid), np.sin(mid)))
            self.base[ix, :2] = self.base[ix[0], :2] + np.r_[np.zeros((1, 2)), np.cumsum(step, axis=0)]
            speed = np.hypot(*self.base[ix, 3:5].T)
            self.base[ix, 2] = yaw
            self.base[ix, 3:5] = speed[:, None] * np.column_stack((np.cos(yaw), np.sin(yaw)))
            self.base[ix, 5] = np.gradient(yaw, t[ix])
        return self

    def solve(self, start=None, lens="found", final=False):
        """`start` is another solve's lenses: "found" keeps the focal lengths, "warm" all of it, "held" also pins it."""
        self.restart(start)
        if lens != "found":
            self.cam = start.copy()
        if lens == "held":
            self.prior = start.copy()
            self.sig = self.sig * HELD_LENS
        self.initialize(self.tracks(False), 2, 30)
        self.ba(35, 5)
        self.prune(9)
        self.ba(25, 2)
        self.initialize(self.tracks(True), 5, 9)
        self.ba(30, 2)
        for gate in (4, 3):
            self.prune(gate)
            self.ba(20, 1.6)
        if final:
            self.prune(3)
            self.ba(35, 1.6, 1)
            self.prune(3)
            self.save()
        return self

    def converge(self, start=None):
        """From generic lenses, or from another solve's to see how far this scene's frames pull it."""
        if start is None:
            self.solve().redrive()
            self.solve(self.cam.copy()).redrive()
            return self.solve(self.cam.copy(), final=True)
        # Settle the path under the given lenses first: on a compass path, half the frames can lose a wide lens.
        prior, sig = self.prior.copy(), self.sig.copy()
        self.solve(start, "held").redrive()
        self.prior, self.sig = prior, sig
        self.solve(start, "warm").redrive()
        return self.solve(self.cam.copy(), "warm", final=True)


def mounts(scene, plane):
    """Car-frame rotation and position of every camera, with the road at z = 0."""
    (scene.w / "ground.json").write_text(json.dumps(plane))
    axes, centre, gauge = align(scene)
    R = axes.T @ B @ Rot.from_rotvec(scene.cam[:, 8:11]).as_matrix()
    return R, (scene.cam[:, 11:14] - centre) @ axes, gauge


def as_rig(scene, R, pos):
    out = {}
    for i, c in enumerate(CAMS):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R[i], pos[i]
        w, h = scene.sizes[i]
        out[c] = dict(
            model="OPENCV_FISHEYE",
            width=int(w),
            height=int(h),
            params=scene.cam[i, :8].tolist(),
            T_ego_cam=T.tolist(),
            time_offset_s=float(scene.cam[i, 14]),
            rs_readout_s=float(scene.cam[i, 15]),
            mask=f"masks/{c}.png",
        )
    return out


def view_angle(p, q):
    """Median angle (degrees) between where two calibrations say the same pixels look.

    Rotation and principal point trade against each other, so comparing rotations alone overstates the difference.
    """
    w, h = p["width"], p["height"]
    uv = np.stack(np.meshgrid(np.linspace(0.1, 0.9, 9) * w, np.linspace(0.2, 0.8, 7) * h), -1).reshape(-1, 1, 2)
    rays = []
    for cam in (p, q):
        fx, fy, cx, cy, *k = cam["params"]
        flat = cv.fisheye.undistortPoints(uv, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(k))[:, 0]
        d = np.column_stack((flat, np.ones(len(flat)))) @ np.asarray(cam["T_ego_cam"])[:3, :3].T
        rays.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    return float(np.degrees(np.median(np.arccos(np.clip((rays[0] * rays[1]).sum(1), -1, 1)))))


def nominal(sizes):
    """Generic HW3 mounts and lenses, as build_prior_rig.py. Not a measurement of any car."""
    out = {}
    for i, c in enumerate(CAMS):
        w, h = sizes[c]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = B[i], POS[i]
        f = float(F_PRIOR[i])
        out[c] = dict(
            model="OPENCV_FISHEYE",
            width=int(w),
            height=int(h),
            params=[f, f, w * 0.5, h * 0.5, 0.0, 0.0, 0.0, 0.0],
            T_ego_cam=T.tolist(),
            time_offset_s=0.0,
            rs_readout_s=0.0,
            mask=f"masks/{c}.png",
        )
    return out


def sees(job):
    """Extract one image's features; False when it is too dark or blank to match."""
    k, c, _ = job
    try:
        extract(job)
    except (TypeError, IndexError, ValueError):  # features.extract has no empty result
        return False
    with np.load(W / "features" / f"{k:03d}_{c}.npz") as f:
        return len(f["p"]) >= MIN_FEATURES


def prepare(frames):
    (W / "features").mkdir(parents=True, exist_ok=True)
    jobs = [(k, c, n) for k, f in enumerate(frames) for c, n in enumerate(f["ns"])]
    with ThreadPoolExecutor(4) as pool:
        usable = list(pool.map(sees, jobs))
    blind = Counter(CAMS[c] for (_, c, _), ok in zip(jobs, usable) if not ok)
    if blind:
        raise WeakEvidence("; ".join(f"{c}: nothing to track in {n} of {len(frames)} frames" for c, n in blind.items()))
    match(frames)
    match(frames, True)


def fit():
    """Solve all fit frames, then each half on its own to see how far the answer moves."""
    full = ShortScene().converge()
    plane = fit_plane(full)
    R, pos, gauge = mounts(full, plane)
    halves = []
    for name in ("A", "B"):
        s = ShortScene(name).converge(full.cam)
        halves.append((s, *mounts(s, plane)[:2]))
    (a, Ra, pa), (b, Rb, pb) = halves
    # A shift all cameras share is the rear axle being placed differently along the car, not a camera moving.
    shift = (pa - pb).mean(0)
    split = {}
    for i, c in enumerate(CAMS):
        split[c] = dict(
            focal_pct=float(100 * abs(a.cam[i, 0] / b.cam[i, 0] - 1)),
            position_cm=float(100 * np.linalg.norm(pa[i] - pb[i] - shift)),
            aim_deg=view_angle(as_rig(a, Ra, pa)[c], as_rig(b, Rb, pb)[c]),
        )
    uv, _ = full.project(full.obs, full.points[full.pi])
    err = np.linalg.norm(uv - full.pixels[full.obs], axis=1)
    cam = full.obs // 3100 % NC
    residual = {c: float(np.sqrt(np.mean(err[cam == i] ** 2))) for i, c in enumerate(CAMS)}
    return as_rig(full, R, pos), dict(
        split=split, axle_shift_cm=float(100 * np.linalg.norm(shift)), fit_rms_px=residual, road=plane, gauge=gauge
    )


def calibrate(hold="end"):
    """Returns (cameras or None, report). None means the evidence is too weak; the report says for which camera."""
    report = dict(method="short-drive self-calibration", accepted=False)
    try:
        frames = select(hold)
        masks()
        prepare(frames)
        report["frames"] = len(frames)
        cameras, details = fit()
        report.update(details)
        report["held_out"] = held = score(cameras)
        report["confidence"] = levels = confidence(held, details["split"])
    except WeakEvidence as e:
        report["reason"] = str(e)
        return None, report
    except SOLVER_ERRORS as e:
        why = "Ceres gave up" if isinstance(e, subprocess.CalledProcessError) else f"{type(e).__name__}: {e}"
        report["reason"] = f"too few consistent points to solve all cameras ({why})"
        return None, report
    report["table"] = describe(levels, held, details["split"])
    weak = [c for c, v in levels.items() if v["level"] == "none"]
    if weak:
        report["reason"] = "; ".join(f"{c}: {levels[c]['why']}" for c in weak)
        return None, report
    if details["axle_shift_cm"] > MAX_AXLE_SHIFT_CM:
        report["reason"] = f"the two halves of the drive place the rear axle {details['axle_shift_cm']:.0f} cm apart"
        return None, report
    if abs(held["scale_error_pct"]) > SCALE_LIMIT_PCT:
        report["reason"] = f"the rig's scale is {held['scale_error_pct']:.1f}% off the car's odometer"
        return None, report
    report["accepted"] = True
    return cameras, report


if __name__ == "__main__":
    cameras, report = calibrate()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration-report.json").write_text(json.dumps(report, indent=1))
    print("\n".join(report.get("table", [])))
    if cameras is None:
        raise SystemExit("No rig written: " + report["reason"])
    (OUT / "rig.json").write_text(json.dumps(dict(source="short-drive self-calibration", cameras=cameras), indent=1))
