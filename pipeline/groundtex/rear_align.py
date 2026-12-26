"""Refine the backup camera against front-placed road paint.

Night 4-camera BA can leave the rear fisheye a few degrees or a few dozen pixels
off the liftgate mount. The atlas lane in the ego lane is mostly owned by the
front camera, so a rear projection error shows up as held-out paint displacement
even when consecutive rear strips register to each other. This search uses only
rear frames that the atlas did not observe, and it skips held-out times when
RS_HOLDOUT is set, so the published rig is not fit to the evaluation blocks.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from pipeline.common.holdout import held
from pipeline.common.rig import frame_table, load_rig
from pipeline.heldout.evaluate import Context, View, paint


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


def _frames(state):
    used = {(row["cam"], row["n"]) for row in _read(Path(state) / "observations.json")}
    have = set.intersection(
        *[
            {int(p.stem) for p in Path("masks", kind, "back").glob("*.png")}
            for kind in ("road", "sky", "dyn")
        ]
    )
    rows = [
        row
        for row in frame_table("back")
        if row["n"] in have
        and ("back", row["n"]) not in used
        and not held(row["t"], margin=0.15)
    ]
    return rows


def _score(ctx, rows):
    cms = []
    for row in rows:
        view = View(ctx, "back", row["n"], row["t"])
        cms.extend(cm for cm, _region in paint(ctx, view))
    if len(cms) < 8:
        return None
    values = np.asarray(cms, float)
    median = float(np.median(values))
    p90 = float(np.percentile(values, 90))
    return dict(
        patches=len(cms),
        median_cm=round(median, 2),
        p90_cm=round(p90, 2),
        cost=median + 0.70 * p90,
    )


def _better(candidate, incumbent):
    if candidate is None:
        return False
    if incumbent is None:
        return True
    if candidate["patches"] < max(8, int(0.75 * incumbent["patches"])):
        return False
    return candidate["cost"] < incumbent["cost"] - 0.4


def run(atlas="work/run/atlas", state="work/run/atlas-state", rig_path="calib/rig.json"):
    atlas = Path(atlas)
    state = Path(state)
    rig_path = Path(rig_path)

    def skip(reason, **extra):
        report = dict(applied=False, reason=reason, **extra)
        Path("work/run").mkdir(parents=True, exist_ok=True)
        _write(Path("work/run/rear-align.json"), report)
        print("rear align skipped", json.dumps(report), flush=True)
        return False

    if "back" not in load_rig(rig_path) or not (atlas / "ground.json").exists():
        return skip("missing backup camera or atlas")
    rows = _frames(state)
    if len(rows) < 6:
        return skip("too few unused rear frames", frames=len(rows))

    ctx = Context(atlas, (640, 480))
    cam = ctx.rig["back"]
    base_T = cam.T_ego_cam.copy()
    base_p = cam.params.copy()
    baseline = _score(ctx, rows)
    if baseline is None:
        return skip("rear paint was not readable", frames=len(rows))
    print("rear align baseline", json.dumps(baseline), "frames", len(rows), flush=True)

    best = dict(yaw=0.0, roll=0.0, cx=0.0)
    best_score = baseline

    def consider(yaw, roll, cx):
        nonlocal best, best_score
        _apply(cam, base_T, base_p, yaw, roll, cx)
        scored = _score(ctx, rows)
        print(
            "rear align trial",
            dict(yaw=yaw, roll=roll, cx=cx),
            json.dumps(scored),
            flush=True,
        )
        if _better(scored, best_score):
            best = dict(yaw=float(yaw), roll=float(roll), cx=float(cx))
            best_score = scored

    for cx in (-28.0, -24.0, -20.0, -16.0, -12.0, -8.0, 8.0):
        consider(0.0, 0.0, cx)
    cx = best["cx"]
    for yaw in (-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, 1.0, 1.5):
        consider(yaw, 0.0, cx)
    yaw = best["yaw"]
    for roll in (-1.0, 1.0, 2.0):
        consider(yaw, roll, cx)

    _apply(cam, base_T, base_p, 0.0, 0.0, 0.0)
    improved = (
        best_score["median_cm"] <= baseline["median_cm"] - 3.0
        and best_score["p90_cm"] <= baseline["p90_cm"] - 2.0
        and (best["yaw"] or best["roll"] or best["cx"])
    )
    report = dict(
        frames=len(rows),
        baseline=baseline,
        selected=best if improved else dict(yaw=0.0, roll=0.0, cx=0.0),
        selected_score=best_score if improved else baseline,
        applied=bool(improved),
    )
    Path("work/run").mkdir(parents=True, exist_ok=True)
    _write(Path("work/run/rear-align.json"), report)
    if not improved:
        print("rear align kept the delivered rig", json.dumps(report), flush=True)
        return False

    doc = _read(rig_path)
    spec = doc["cameras"]["back"]
    T = np.array(spec["T_ego_cam"], float)
    rot = Rot.from_euler("ZYX", [best["yaw"], 0.0, best["roll"]], degrees=True).as_matrix()
    T[:3, :3] = rot @ T[:3, :3]
    spec["T_ego_cam"] = T.tolist()
    spec["params"] = list(spec["params"])
    spec["params"][2] = float(spec["params"][2] + best["cx"])
    _write(rig_path, doc)
    print("rear align applied", json.dumps(report), flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas", default="work/run/atlas")
    parser.add_argument("--state", default="work/run/atlas-state")
    parser.add_argument("--rig", default="calib/rig.json")
    args = parser.parse_args()
    run(args.atlas, args.state, args.rig)
