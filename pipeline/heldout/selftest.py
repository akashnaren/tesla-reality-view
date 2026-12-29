"""Check the held-out scores against errors injected into a synthetic road. No footage, no GPU.

    python -m pipeline.heldout.selftest

A flat 80 m road is photographed by four fisheye lenses. The atlas is the same road with a known shift of the
markings, a known brightness step between two sources, and light that moves with one lens. Exits non-zero when
a score does not report what was injected.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.common.cams import CAMS_4
from pipeline.common.rig import Camera

REPO = Path(__file__).resolve().parents[2]
SIZE = (640, 480)
FPS, SECONDS, SPEED = 10, 6.0, 8.0
HOLD = "2:0.4:1"
TILE, TEXEL = 10.24, 0.02
SHIFT = 0.08  # metres, across the road
STEP = 1.12  # brightness ratio between the two atlas sources
LENS = dict(front=(0, -3, 1.9, 0, 1.45, 850), back=(180, -32, -0.9, 0, 0.95, 260),
            left_repeater=(148, -3, 2.4, 0.9, 0.8, 520), right_repeater=(-148, -3, 2.4, -0.9, 0.8, 520))
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def road(xy):
    """Grey code values: asphalt, two edge lines and dashes with ends, so every shift is visible."""
    x, y = xy[..., 0], xy[..., 1]
    value = 70 + 6 * np.sin(1.3 * x) * np.cos(0.9 * y)
    paint = (np.abs(np.abs(y) - 1.7) < 0.08) & (np.mod(x, 3) < 1.5)
    paint |= (np.abs(np.abs(y) - 3.4) < 0.08) & (np.mod(x + 0.8, 4) < 2.2)
    return np.where(paint, 170.0, value)


def build(root):
    for d in ("calib/masks", "data/drive/cams", "photo", "work/run/atlas/tiles", "work/run/atlas-state/state"):
        (root / d).mkdir(parents=True)
    spec = {}
    for name, (yaw, pitch, x, y, z, f) in LENS.items():
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("ZY", [yaw, -pitch], degrees=True).as_matrix() @ OPTICAL
        T[:3, 3] = x, y, z
        spec[name] = dict(width=SIZE[0], height=SIZE[1], model="OPENCV_FISHEYE", params=[f, f, 320, 240, 0, 0, 0, 0],
                          T_ego_cam=T.tolist(), time_offset_s=0.0, rs_readout_s=0.0, mask=f"masks/{name}.png")
        cv.imwrite(str(root / f"calib/masks/{name}.png"), np.full(SIZE[::-1], 255, "B"))
    (root / "calib/rig.json").write_text(json.dumps(dict(cameras=spec)))
    t = np.arange(0, SECONDS, 1 / FPS)
    np.savez(root / "data/drive/timeline.npz", t=t, x=t * SPEED, y=t * 0, yaw=t * 0, speed=t * 0 + SPEED)
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5)
    lamp = np.exp(-0.7 * np.hypot(u / SIZE[0] - 0.5, v / SIZE[1] - 0.5))  # fixed to the back lens
    for name in CAMS_4:
        cam = Camera(name, spec[name], root / "calib")
        for d in ("frames",):
            (root / "data/drive" / d / name).mkdir(parents=True)
        for k in ("road", "sky", "dyn"):
            (root / "masks" / k / name).mkdir(parents=True)
        ray = np.nan_to_num(cam.unproject(np.stack([u, v], -1))) @ cam.T_ego_cam[:3, :3].T
        down = ray[..., 2] < -0.02
        reach = np.where(down, cam.T_ego_cam[2, 3] / np.where(down, -ray[..., 2], 1), 0)
        ego = cam.T_ego_cam[:2, 3] + reach[..., None] * ray[..., :2]
        for n, s in enumerate(t):
            grey = np.where(down, road(ego + [s * SPEED, 0]), 12.0) * (lamp if name == "back" else 1)
            im = np.repeat(np.uint8(grey + 0.5)[..., None], 3, 2)
            cv.imwrite(str(root / f"data/drive/frames/{name}/{n:06d}.jpg"), im, [cv.IMWRITE_JPEG_QUALITY, 97])
            for k, m in (("road", down), ("sky", ~down), ("dyn", down & False)):
                cv.imwrite(str(root / f"masks/{k}/{name}/{n:06d}.png"), np.uint8(m) * 255)
        rows = [dict(n=n, t=float(s)) for n, s in enumerate(t)]
        (root / f"data/drive/cams/{name}.json").write_text(json.dumps(rows))
    count = len(t)
    np.savez(root / "photo/stitched-ground-v2.npz", names=np.array(CAMS_4), sizes=np.tile(SIZE, (4, 1)),
             ns=np.tile(np.arange(count)[:, None], (1, 4)), gain=np.zeros((count, 4, 3)),
             shade=np.zeros((1, 4, 33, 3)), epoch=np.zeros(count, int))
    dtype = np.dtype([("rgb", "u1", 3), ("q", "f2"), ("id", "i4"), ("ok", "u1")])
    tiles = []
    side, coarse = round(TILE / TEXEL), 256
    for i in range(-1, 6):
        for j in range(-1, 1):
            x, y = np.meshgrid((np.arange(side) + 0.5) * TEXEL + i * TILE, (np.arange(side) + 0.5) * TEXEL + j * TILE)
            value = road(np.stack([x, y - SHIFT], -1)) * np.where(x > 3 * TILE - 5, STEP, 1)
            rgba = np.dstack([np.repeat(np.uint8(np.clip(value, 0, 255))[..., None], 3, 2), np.full(x.shape, 255, "B")])
            name = f"tiles/{i}_{j}.png"
            cv.imwrite(str(root / "work/run/atlas" / name), rgba)
            tiles.append(dict(id=f"{i}_{j}", bounds=[i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE], pixels=side,
                              gutter=0, texelSize=TEXEL, texture=name, grid=dict(rows=9, cols=9, z=[0.0] * 81)))
            a = np.zeros((coarse, coarse), dtype)
            a["ok"], a["q"] = 1, 1
            a["id"] = 1 + ((np.arange(coarse) + 0.5) * TILE / coarse + i * TILE > 3 * TILE - 5)
            np.save(root / f"work/run/atlas-state/state/{i}_{j}.npy", a)
    (root / "work/run/atlas/ground.json").write_text(json.dumps(dict(tiles=tiles)))
    (root / "work/run/atlas-state/observations.json").write_text(json.dumps([dict(cam="front", n=0), dict(cam="back", n=1)]))


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build(root)
        # An RS left over in the shell points at another drive, which must not leak into the scores.
        env = dict(os.environ, RS_HOLDOUT=HOLD, PYTHONPATH=str(REPO), RS=str(root / "another-drive"))
        subprocess.run([sys.executable, "-m", "pipeline.heldout.evaluate", "--out", "report"], cwd=root, env=env, check=True)
        got = json.loads((root / "report/summary.json").read_text())
    back = got["cameras"]["back"]["road_path"]
    checks = {
        f"paint shift {got['paint']['all']} should be {100 * SHIFT:.0f} cm":
            abs(got["paint"]["all"].get("median_cm", 0) - 100 * SHIFT) < 1.5,
        f"seam step {got['seams']['step_pct']} should be {100 * (STEP - 1):.0f} %":
            abs(got["seams"]["step_pct"] - 100 * (STEP - 1)) < 3,  # the noise floor and the blur take a little
        f"no step inside a source: {got['seams']['within_photo_pct']} %": got["seams"]["within_photo_pct"] < 1.5,
        f"lens light removed: {back['log_rms']} to {back['lit_rms']}": back["lit_rms"] < 0.6 * back["log_rms"],
        f"flat road height: {got['height']['plane_cm_p95']} cm": got["height"]["plane_cm_p95"] < 0.1,
        "nothing upright is claimed": got["overall"].get("upright", {}).get("coverage", 0) == 0,
    }
    for text, ok in checks.items():
        print("ok  " if ok else "FAIL", text)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
