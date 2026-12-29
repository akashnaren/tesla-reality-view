"""Refine backup and repeater cameras against front-placed road paint.

Night 4-camera BA can leave the rear fisheye a few degrees or a few dozen pixels
off the liftgate mount, and the repeaters a smaller residual off the B-pillar
look. The atlas lane in the ego lane is mostly owned by the front camera, so a
projection error shows up as held-out paint displacement even when consecutive
strips of the same lens register to each other. This search uses only frames
that the atlas did not observe, and it skips held-out times when RS_HOLDOUT is
set, so the published rig is not fit to the evaluation blocks.
"""

import argparse
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from pipeline.common.holdout import held
from pipeline.common.render_target import require_render_host
from pipeline.common.rig import T_world_cam, frame_table, load_rig
from pipeline.heldout.evaluate import Context, View, paint

ALIGN_CAMS = ("back", "left_repeater", "right_repeater")
# Fixed seed and a unit stride. The scored set is the sorted unused frames.
# A stride above 1 would drop frames and move the cost.
ALIGN_SEED = 9
ALIGN_STRIDE = 1
SEARCH = {
    "back": dict(
        cx=(-28.0, -24.0, -20.0, -16.0, -12.0, -8.0, -6.0, -4.0, -2.0, 2.0, 4.0, 6.0, 8.0),
        yaw=(-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.5),
        roll=(-1.0, -0.5, 0.5, 1.0, 2.0),
        median_drop=3.0,
        p90_drop=2.0,
    ),
    "left_repeater": dict(
        cx=(-16.0, -12.0, -8.0, -4.0, -2.0, 2.0, 4.0, 8.0, 12.0),
        yaw=(-2.0, -1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5),
        roll=(-1.5, -1.0, -0.5, 0.5, 1.0, 1.5),
        median_drop=2.0,
        p90_drop=1.5,
    ),
    "right_repeater": dict(
        cx=(-16.0, -12.0, -8.0, -4.0, -2.0, 2.0, 4.0, 8.0, 12.0),
        yaw=(-2.0, -1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5),
        roll=(-1.5, -1.0, -0.5, 0.5, 1.0, 1.5),
        median_drop=2.0,
        p90_drop=1.5,
    ),
}


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, doc):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    tmp.replace(path)


def _apply(cam, base_T, base_p, yaw, roll, cx):
    rot = Rot.from_euler("ZYX", [yaw, 0.0, roll], degrees=True).as_matrix()
    T = base_T.copy()
    T[:3, :3] = rot @ base_T[:3, :3]
    cam.T_ego_cam = T
    params = base_p.copy()
    params[2] += cx
    cam.params = params


def select_align_rows(rows, stride=ALIGN_STRIDE):
    """Sort scoring frames by number, then keep a fixed stride.

    The same rows in any order must produce the same scored set.
    """
    ordered = sorted(rows, key=lambda row: (int(row["n"]), float(row["t"])))
    step = max(int(stride), 1)
    return ordered[::step]


def unused_rows(state, cam, margin=0.15):
    """Frames of `cam` that the atlas did not observe and that are outside RS_HOLDOUT."""
    used = {(row["cam"], row["n"]) for row in _read(Path(state) / "observations.json")}
    have = set.intersection(
        *[
            {int(p.stem) for p in Path("masks", kind, cam).glob("*.png")}
            for kind in ("road", "sky", "dyn")
        ]
    )
    rows = [
        row
        for row in frame_table(cam)
        if row["n"] in have
        and (cam, row["n"]) not in used
        and not held(row["t"], margin=margin)
    ]
    return select_align_rows(rows)


def _frames(state):
    return unused_rows(state, "back")


# Main's back-camera candidate. The fine grid already contains these values;
# the fallback re-scores this pose and keeps it when its cost is lower.
MAIN_BACK = dict(yaw=0.0, roll=0.0, cx=8.0)


# A candidate that loses a baseline patch is charged the baseline residual
# plus this penalty, so dropping a hard patch cannot lower the cost.
LOST_PATCH_CM = 8.0


def split_align_rows(rows):
    """Even sorted frames tune the pose. Odd frames only validate the choice."""
    ordered = select_align_rows(rows)
    return ordered[::2], ordered[1::2]


# Back patches are scored only where a repeater also sees the same ground.
# A repeater patch is scored only where the backup camera also sees it.
PARTNER_CAMS = {
    "back": ("left_repeater", "right_repeater"),
    "left_repeater": ("back",),
    "right_repeater": ("back",),
}
PATCH_METRES = 0.04
PATCH_SIDE = 64


def nearest_row(rows, t):
    """Closest frame time. A tie keeps the lower frame number."""
    return min(rows, key=lambda row: (abs(float(row["t"]) - float(t)), int(row["n"])))


def shared_cells(cells, partner_seen):
    """Keep a ground patch only when a partner camera also sees its centre."""
    kept = []
    for cell, seen in zip(cells, partner_seen):
        if seen:
            kept.append((int(cell[0]), int(cell[1])))
    return kept


def _partner_rows(cam):
    partners = PARTNER_CAMS.get(cam, ())
    out = {}
    for name in partners:
        try:
            rows = frame_table(name)
        except (OSError, KeyError, ValueError):
            continue
        have = {int(path.stem) for path in Path("masks/road", name).glob("*.png")}
        rows = [row for row in rows if int(row["n"]) in have]
        if rows:
            out[name] = rows
    return out


def mask_pixels(uv, camera_width, camera_height, mask_shape):
    """Map camera pixel centres onto a road mask that may be a different size."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    mask_h, mask_w = int(mask_shape[0]), int(mask_shape[1])
    scale = np.array(
        [mask_w / float(camera_width), mask_h / float(camera_height)],
        float,
    )
    px = np.rint(np.nan_to_num(uv) * scale).astype(int)
    px[:, 0] = np.clip(px[:, 0], 0, max(mask_w - 1, 0))
    px[:, 1] = np.clip(px[:, 1], 0, max(mask_h - 1, 0))
    return px


def ground_seen(ctx, cam_name, n, t, xy):
    """True where the ground point lands on road inside this camera."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if cam_name not in ctx.rig or len(xy) == 0:
        return np.zeros(len(xy), bool)
    camera = ctx.rig[cam_name]
    height = np.asarray(ctx.atlas.height(xy), float).reshape(-1)
    world = np.concatenate([xy, height[:, None]], -1)
    T = T_world_cam(camera, t, camera.height / 2, ctx.traj)
    cam_xyz = np.einsum("ji,nj->ni", T[:3, :3], world - T[:3, 3])
    uv, ok = camera.project(cam_xyz)
    ok = np.asarray(ok, bool) & np.isfinite(height) & np.all(np.isfinite(uv), axis=-1)
    road = cv.imread(f"masks/road/{cam_name}/{int(n):06d}.png", cv.IMREAD_UNCHANGED)
    if road is None:
        return np.zeros(len(xy), bool)
    px = mask_pixels(uv, camera.width, camera.height, road.shape)
    return ok & (road[px[:, 1], px[:, 0]] != 0)


def overlap_cells(ctx, view, cam):
    """Road patches this camera sees whose centre a partner camera also sees."""
    road = (view.region["road_path"] | view.region["road_beside"]) & (view.reach < 18)
    span = PATCH_METRES * PATCH_SIDE
    cells = np.unique(np.floor(view.xy[road] / span).astype(int), axis=0)
    if len(cells) == 0:
        return []
    centres = cells * span + 0.5 * span
    partners = _partner_rows(cam)
    if not partners:
        return []
    seen = np.zeros(len(cells), bool)
    for name, rows in partners.items():
        row = nearest_row(rows, view.t)
        seen |= ground_seen(ctx, name, row["n"], row["t"], centres)
    return shared_cells(cells, seen)


def _measure(ctx, rows, cam="back", cells_by_frame=None):
    """Residuals keyed by (frame, ground patch), plus the scored cells."""
    cv.setNumThreads(1)
    cv.setRNGSeed(ALIGN_SEED)
    found = {}
    cells_out = {}
    for row in select_align_rows(rows):
        view = View(ctx, cam, row["n"], row["t"])
        if cells_by_frame is None:
            cells = overlap_cells(ctx, view, cam)
        else:
            cells = cells_by_frame.get(int(row["n"]), [])
        cells_out[int(row["n"])] = [(int(cell[0]), int(cell[1])) for cell in cells]
        for cm, _region, key in paint(ctx, view, keyed=True, cells=cells):
            found[tuple(key)] = float(cm)
    return found, cells_out


def score_common(found, baseline_found, cam="back"):
    """Score one candidate on the baseline patch keys.

    A missing key keeps the baseline residual and adds LOST_PATCH_CM.
    """
    keys = sorted(baseline_found)
    need = 8 if cam == "back" else 4
    if len(keys) < need:
        return None
    residuals = []
    lost = 0
    for key in keys:
        if key in found:
            residuals.append(dict(frame=key[0], patch=[key[1], key[2]], cm=round(found[key], 3), lost=False))
        else:
            lost += 1
            residuals.append(
                dict(
                    frame=key[0],
                    patch=[key[1], key[2]],
                    cm=round(baseline_found[key] + LOST_PATCH_CM, 3),
                    lost=True,
                )
            )
    values = np.asarray([row["cm"] for row in residuals], float)
    median = float(np.median(values))
    p90 = float(np.percentile(values, 90))
    by_frame = {}
    for row in residuals:
        by_frame.setdefault(str(row["frame"]), []).append(row["cm"])
    frames = {
        frame: dict(
            patches=len(cms),
            median_cm=round(float(np.median(cms)), 2),
            p90_cm=round(float(np.percentile(cms, 90)), 2),
        )
        for frame, cms in by_frame.items()
    }
    return dict(
        patches=len(residuals),
        lost=lost,
        median_cm=round(median, 2),
        p90_cm=round(p90, 2),
        cost=median + 0.70 * p90,
        residuals=residuals,
        frames=frames,
    )


def _score(ctx, rows, cam="back", baseline_found=None, cells_by_frame=None):
    found, cells = _measure(ctx, rows, cam, cells_by_frame)
    base = found if baseline_found is None else baseline_found
    scored = score_common(found, base, cam)
    return scored, found, cells


def _better(candidate, incumbent):
    if candidate is None:
        return False
    if incumbent is None:
        return True
    if candidate["patches"] < max(8, int(0.75 * incumbent["patches"])):
        return False
    return candidate["cost"] < incumbent["cost"] - 0.4


def _improved(best, baseline, best_score, spec):
    if best_score is None or baseline is None:
        return False
    if not (best["yaw"] or best["roll"] or best["cx"]):
        return False
    if best_score["patches"] < max(4, int(0.75 * baseline["patches"])):
        return False
    # Repeaters were not aligned on main. Apply one only when median and p90
    # both drop, so a cost dip cannot move the right seam.
    if spec.get("cam") in ("left_repeater", "right_repeater"):
        return (
            best_score["median_cm"] <= baseline["median_cm"] - spec["median_drop"]
            and best_score["p90_cm"] <= baseline["p90_cm"] - spec["p90_drop"]
        )
    # Apply a clear cost win that does not give back the median. A p90 rise
    # rejected the round-6 back trial whose cost fell from 25.75 to 20.47.
    return (
        best_score["cost"] <= baseline["cost"] - 2.0
        and best_score["median_cm"] <= baseline["median_cm"]
    )


def _prefer_lower_cost(trials, best, best_score):
    """Keep the lowest-cost scored trial. Greedy order can miss a later yaw."""
    chosen = best
    chosen_score = best_score
    for trial in trials:
        scored = trial.get("score")
        if scored is None or chosen_score is None:
            if scored is not None and chosen_score is None:
                chosen = dict(yaw=trial["yaw"], roll=trial["roll"], cx=trial["cx"])
                chosen_score = scored
            continue
        if scored["patches"] < max(8, int(0.75 * chosen_score["patches"])):
            continue
        if scored["cost"] < chosen_score["cost"]:
            chosen = dict(yaw=trial["yaw"], roll=trial["roll"], cx=trial["cx"])
            chosen_score = scored
    return chosen, chosen_score


def align_camera(ctx, cam_name, rows, rig_path):
    spec = SEARCH[cam_name]
    cam = ctx.rig[cam_name]
    base_T = cam.T_ego_cam.copy()
    base_p = cam.params.copy()
    tune_rows, validation_rows = split_align_rows(rows)
    baseline, baseline_found, baseline_cells = _score(ctx, tune_rows, cam_name)
    if baseline is None:
        return dict(applied=False, reason="paint was not readable", frames=len(rows), cam=cam_name)
    print(
        cam_name,
        "align baseline",
        json.dumps({k: baseline[k] for k in ("patches", "median_cm", "p90_cm", "cost")}),
        "tune",
        len(tune_rows),
        "validation",
        len(validation_rows),
        flush=True,
    )

    best = dict(yaw=0.0, roll=0.0, cx=0.0)
    best_score = baseline
    trials = []

    def consider(yaw, roll, cx):
        nonlocal best, best_score
        _apply(cam, base_T, base_p, yaw, roll, cx)
        scored, _found, _cells = _score(ctx, tune_rows, cam_name, baseline_found, baseline_cells)
        trials.append(dict(yaw=float(yaw), roll=float(roll), cx=float(cx), score=scored))
        summary = None if scored is None else {k: scored[k] for k in ("patches", "lost", "median_cm", "p90_cm", "cost")}
        print(
            cam_name,
            "align trial",
            dict(yaw=yaw, roll=roll, cx=cx),
            json.dumps(summary),
            flush=True,
        )
        if _better(scored, best_score):
            best = dict(yaw=float(yaw), roll=float(roll), cx=float(cx))
            best_score = scored

    for cx in spec["cx"]:
        consider(0.0, 0.0, cx)
    cx = best["cx"]
    for yaw in spec["yaw"]:
        consider(yaw, 0.0, cx)
    yaw = best["yaw"]
    for roll in spec["roll"]:
        consider(yaw, roll, cx)
    if cam_name == "back" and not any(
        trial["yaw"] == MAIN_BACK["yaw"]
        and trial["roll"] == MAIN_BACK["roll"]
        and trial["cx"] == MAIN_BACK["cx"]
        for trial in trials
    ):
        consider(MAIN_BACK["yaw"], MAIN_BACK["roll"], MAIN_BACK["cx"])
    best, best_score = _prefer_lower_cost(trials, best, best_score)

    _apply(cam, base_T, base_p, 0.0, 0.0, 0.0)
    gate = dict(spec, cam=cam_name)
    # Tune gate stays the round-7 rule: cost drop of at least 2, median not worse.
    # The chosen pose is then scored on the odd frames, which did not pick it.
    tune_ok = _improved(best, baseline, best_score, gate)
    validation = None
    validation_baseline = None
    validation_ok = False
    # Score the odd frames even when the tune gate fails, so the log shows
    # the held-out cost. The apply rule still requires the tune gate.
    if validation_rows:
        validation_baseline, validation_found, validation_cells = _score(
            ctx, validation_rows, cam_name
        )
        if validation_baseline is not None:
            _apply(cam, base_T, base_p, best["yaw"], best["roll"], best["cx"])
            validation, _found, _cells = _score(
                ctx, validation_rows, cam_name, validation_found, validation_cells
            )
            _apply(cam, base_T, base_p, 0.0, 0.0, 0.0)
            validation_ok = (
                tune_ok
                and validation is not None
                and validation["cost"] < validation_baseline["cost"]
                and validation["median_cm"] <= validation_baseline["median_cm"]
            )
        print(
            cam_name,
            "align validation",
            json.dumps(
                dict(
                    tune_ok=bool(tune_ok),
                    baseline=None
                    if validation_baseline is None
                    else {
                        key: validation_baseline[key]
                        for key in ("patches", "lost", "median_cm", "p90_cm", "cost")
                    },
                    best=None
                    if validation is None
                    else {
                        key: validation[key]
                        for key in ("patches", "lost", "median_cm", "p90_cm", "cost")
                    },
                )
            ),
            flush=True,
        )
    improved = bool(tune_ok and validation_ok)
    report = dict(
        cam=cam_name,
        frames=len(rows),
        tune_frames=[int(row["n"]) for row in tune_rows],
        validation_frames=[int(row["n"]) for row in validation_rows],
        baseline=baseline,
        validation_baseline=validation_baseline,
        validation_score=validation,
        selected=best if improved else dict(yaw=0.0, roll=0.0, cx=0.0),
        selected_score=best_score if improved else baseline,
        best_trial=best,
        best_trial_score=best_score,
        trials=trials,
        applied=bool(improved),
        rule="tune cost drop >= 2 and median not worse; validation cost and median must improve",
    )
    if not improved:
        print(cam_name, "align kept the delivered rig", json.dumps(report), flush=True)
        return report

    doc = _read(rig_path)
    camera = doc["cameras"][cam_name]
    T = np.array(camera["T_ego_cam"], float)
    rot = Rot.from_euler("ZYX", [best["yaw"], 0.0, best["roll"]], degrees=True).as_matrix()
    T[:3, :3] = rot @ T[:3, :3]
    camera["T_ego_cam"] = T.tolist()
    camera["params"] = list(camera["params"])
    camera["params"][2] = float(camera["params"][2] + best["cx"])
    _write(rig_path, doc)
    print(cam_name, "align applied", json.dumps(report), flush=True)
    return report


def repeater_align_enabled():
    """Repeater search stays off unless GT_REPEATER_ALIGN=1. Main aligns back only."""
    return os.getenv("GT_REPEATER_ALIGN") == "1"


def run(atlas="work/run/atlas", state="work/run/atlas-state", rig_path="calib/rig.json"):
    atlas = Path(atlas)
    state = Path(state)
    rig_path = Path(rig_path)

    def skip(reason, **extra):
        report = dict(applied=False, reason=reason, **extra)
        Path("work/run").mkdir(parents=True, exist_ok=True)
        _write(Path("work/run/rear-align.json"), report)
        _write(Path("work/run/rig-align.json"), dict(applied=False, cameras={}, reason=reason))
        print("rear align skipped", json.dumps(report), flush=True)
        return False

    rig = load_rig(rig_path)
    if "back" not in rig or not (atlas / "ground.json").exists():
        return skip("missing backup camera or atlas")

    ctx = Context(atlas, (640, 480))
    reports = {}
    # Main aligns only the backup camera. Repeater search is off unless asked.
    cams = ALIGN_CAMS if repeater_align_enabled() else ("back",)
    for cam_name in cams:
        if cam_name not in rig:
            reports[cam_name] = dict(applied=False, reason="camera missing", cam=cam_name)
            continue
        rows = unused_rows(state, cam_name)
        if len(rows) < 6:
            reports[cam_name] = dict(
                applied=False, reason="too few unused frames", frames=len(rows), cam=cam_name
            )
            print(cam_name, "align skipped", json.dumps(reports[cam_name]), flush=True)
            continue
        reports[cam_name] = align_camera(ctx, cam_name, rows, rig_path)

    back = reports.get("back", dict(applied=False, reason="missing backup camera"))
    Path("work/run").mkdir(parents=True, exist_ok=True)
    _write(Path("work/run/rear-align.json"), back)
    applied = any(item.get("applied") for item in reports.values())
    _write(
        Path("work/run/rig-align.json"),
        dict(applied=applied, cameras=reports),
    )
    if not applied:
        print("rig align kept the delivered cameras", json.dumps(reports), flush=True)
        return False
    print("rig align applied", json.dumps({k: v.get("applied") for k, v in reports.items()}), flush=True)
    return True


if __name__ == "__main__":
    require_render_host()
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas", default="work/run/atlas")
    parser.add_argument("--state", default="work/run/atlas-state")
    parser.add_argument("--rig", default="calib/rig.json")
    args = parser.parse_args()
    run(args.atlas, args.state, args.rig)
