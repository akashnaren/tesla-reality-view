"""Score a fixed rig on road it was not fitted to, one camera at a time.

Both tests predict where a camera should see a point and compare with where it did, on the held-out frames only.

cross   the point is triangulated from another camera.
motion  the car's path is solved without this camera, then the point from its own other frames. A front lens
        shares almost no view with the others, so this is often the only test with enough points to judge it.
"""

import subprocess

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from deliver import transfers
from features import CAMS, DATA, NC, W
from solve import B, Scene

# Native pixels at 1280 wide. The stored-rig check (run/calibration.py) warns at the first pair of limits, and calls a
# rig wrong at 5.36 px in a 1448 px image, which is the second; the front lens keeps the same ratio between them.
LIMIT_PX = dict.fromkeys(CAMS, 3.0) | {"front": 5.0}
WRONG_PX = dict.fromkeys(CAMS, 4.7) | {"front": 7.9}
# Guesses at the frame spacing for the blind path solve.
STARTS_M = (0.95, 0.6, 1.3)
# A rig whose cameras do not agree can still pass camera by camera, but not cover the distance the odometer measured.
SCALE_LIMIT_PCT = 6.0
MIN_TARGETS = 30
MIN_MOTION_TARGETS = 100
SPLIT_LIMITS = dict(focal_pct=3.0, position_cm=20.0, aim_deg=1.0)


def load_rig(scene, cameras):
    for i, c in enumerate(CAMS):
        q = cameras[c]
        T = np.asarray(q["T_ego_cam"])
        turn = Rot.from_matrix(B[i].T @ T[:3, :3]).as_rotvec()
        scene.cam[i] = np.r_[q["params"], turn, T[:3, 3], q["time_offset_s"], q["rs_readout_s"]]
    scene.prior[:] = scene.cam  # ba.cpp bounds the lens around the prior, and rejects a fixed rig outside it


def blind_path(cameras, without=None):
    """Solve the held-out frames' poses with the rig fixed and no odometry; `without` drops one camera.

    Only the images hold this path, so a start can end in the wrong place or make Ceres give up. Keep the one that
    explains most of what the cameras in use saw; the dropped camera has no say.
    """
    best, failed = None, None
    for start in STARTS_M:
        try:
            s = path_from(cameras, without, start)
        except subprocess.CalledProcessError as e:
            failed = e
            continue
        if best is None or len(s.obs) > len(best.obs):
            best = s
    if best is None:
        raise failed
    return best


def path_from(cameras, without, start):
    s = Scene("scale")
    s.w = W / f"held-{without or 'all'}"
    s.w.mkdir(exist_ok=True)
    load_rig(s, cameras)
    ix = np.flatnonzero(s.valid)
    ts = np.array([s.fr[k]["t"] for k in ix])
    s.base[:] = 0
    s.base[ix, 0] = start * np.arange(len(ix))

    def velocities():
        s.base[ix, 3:5] = np.gradient(s.base[ix, :2] + s.dtfr[ix, 3:5], ts, axis=0)
        s.base[ix, 5] = np.gradient(s.base[ix, 2] + s.dtfr[ix, 2], ts)

    def tracks():
        found = s.tracks(True)
        if without is None:
            return found
        skip = CAMS.index(without)
        found = [[n for n in x if n // 3100 % NC != skip] for x in found]
        return [x for x in found if len(x) >= 3]

    velocities()
    for limit, cut, steps, loss in ((7, 24, 55, 3), (12, 12, 45, 2.5)):
        s.initialize(tracks(), limit, cut)
        s.ba(steps, loss, 2)
        velocities()
    s.prune(4)
    s.ba(35, 1.7, 2)
    return s


def per_target(targets, errors):
    """One residual per image feature, however many source sets predicted it."""
    out = {}
    for n, e in zip(targets.tolist(), errors.tolist()):
        out.setdefault(n, []).append(e)
    return {n: float(np.median(e)) for n, e in out.items()}


def cross_errors(s):
    try:
        targets, _, uv = transfers(s)
    except IndexError:  # deliver.transfers has no empty result
        return {c: {} for c in CAMS}
    err = np.linalg.norm(s.pixels[targets] - uv, axis=1)
    cam = targets // 3100 % NC
    return {c: per_target(targets[cam == i], err[cam == i]) for i, c in enumerate(CAMS)}


def motion_errors(s, camera):
    """Leave one frame out of each of the camera's own tracks, along a path the camera did not help solve."""
    c = CAMS.index(camera)
    tracks = [x for x in s.tracks(False) if x[0] // 3100 % NC == c and len(x) >= 4]
    targets, points = [], []
    for x in tracks:
        n = np.array(x)
        O, r = s.rays(n)
        M = np.eye(3) - r[:, :, None] * r[:, None, :]
        b = np.einsum("nij,nj->ni", M, O)
        for j in range(len(n)):
            keep = np.arange(len(n)) != j
            A = M[keep].sum(0)
            if np.linalg.eigvalsh(A)[0] / keep.sum() < 0.00013:
                continue
            X = np.linalg.solve(A, b[keep].sum(0))
            depth = np.einsum("ij,ij->i", X - O[keep], r[keep])
            if depth.min() > 0.3 and depth.max() < 175:
                targets.append(n[j])
                points.append(X)
    if not targets:
        return {}
    targets = np.array(targets)
    uv, z = s.project(targets, np.array(points))
    err = np.linalg.norm(s.pixels[targets] - uv, axis=1)
    return per_target(targets[z > 0.03], err[z > 0.03])


def score(cameras, raw=False):
    """Held-out errors per camera, and how far the rig's own scale is from the car's odometer."""
    s = blind_path(cameras)
    cross = cross_errors(s)
    motion = {c: motion_errors(blind_path(cameras, without=c), c) for c in CAMS}
    ix = np.flatnonzero(s.valid)
    path = s.dtfr[ix, 3:] + np.pad(s.base[ix, :2], ((0, 0), (0, 1)))
    tl = np.load(DATA / "timeline.npz")
    driven = np.interp([s.fr[ix[0]]["t"], s.fr[ix[-1]]["t"]], tl["t"], odometer(tl))
    out = dict(
        interval_s=[s.fr[ix[0]]["t"], s.fr[ix[-1]]["t"]],
        scale_error_pct=float(100 * (np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / np.ptp(driven) - 1)),
    )
    for name, errors in (("cross", cross), ("motion", motion)):
        out[name] = {
            c: dict(targets=len(e), median_px=float(np.median(list(e.values()))) if e else None)
            for c, e in errors.items()
        }
        if raw:
            out[name + "_errors"] = errors
    return out


def over_limit(held):
    """Cameras with enough held-out points to be judged, and an error that means the rig is wrong."""
    out = {}
    for test, least in (("cross", MIN_TARGETS), ("motion", MIN_MOTION_TARGETS)):
        for c, q in held[test].items():
            if q["targets"] >= least and q["median_px"] > WRONG_PX[c]:
                out[c] = max(out.get(c, 0.0), q["median_px"])
    return out


def misfit(held):
    """Why a rig is wrong for the held-out frames, or an empty string."""
    bad = [f"{c} {v:.1f} px" for c, v in over_limit(held).items()]
    if abs(held["scale_error_pct"]) > SCALE_LIMIT_PCT:
        bad.insert(0, f"scale off by {held['scale_error_pct']:.1f}%")
    return ", ".join(bad)


def odometer(tl):
    return np.r_[0, np.cumsum(np.hypot(np.diff(tl["x"]), np.diff(tl["y"])))]


def confidence(held, split):
    """high: two independent tests agree. medium: one does. low: one is off. none: no test can judge it, or it is wrong."""
    out, wrong = {}, over_limit(held)
    for c in CAMS:
        x, m = held["cross"][c], held["motion"][c]
        enough = [x["targets"] >= MIN_TARGETS, m["targets"] >= MIN_MOTION_TARGETS]
        good = [ok and q["median_px"] <= LIMIT_PX[c] for ok, q in zip(enough, (x, m))]
        moved = [f"{k} {split[c][k]:.1f}" for k, lim in SPLIT_LIMITS.items() if split[c][k] > lim]
        if moved:
            level, why = "none", "the two halves of the drive disagree: " + ", ".join(moved)
        elif all(good):
            level, why = "high", "agrees with the other cameras and with the car's motion"
        elif c in wrong:
            level, why = "none", f"held-out error of {wrong[c]:.1f} px, over {WRONG_PX[c]:.1f}"
        elif any(e and not g for e, g in zip(enough, good)):
            level, why = "low", f"held-out error over {LIMIT_PX[c]:.0f} px, but not enough to call it wrong"
        elif good[0]:
            level, why = "medium", "agrees with the other cameras; too few points to test against motion"
        elif good[1]:
            level, why = "medium", f"agrees with the car's motion; only {x['targets']} points shared with other cameras"
        else:
            level, why = "none", f"only {x['targets']} shared and {m['targets']} own points on the held-out road"
        out[c] = dict(level=level, why=why)
    return out


def describe(levels, held, split):
    px = lambda q: f"{q['median_px']:.2f} px on {q['targets']}" if q["targets"] else "no points"
    lines = ["camera            confidence  vs other cameras     vs car motion        halves differ by"]
    for c in CAMS:
        d = split[c]
        moved = f"{d['focal_pct']:.1f}% focal, {d['position_cm']:.0f} cm, {d['aim_deg']:.2f} deg"
        row = (c, levels[c]["level"], px(held["cross"][c]), px(held["motion"][c]), moved)
        lines.append("{:17} {:11} {:20} {:20} {}".format(*row))
    return lines
