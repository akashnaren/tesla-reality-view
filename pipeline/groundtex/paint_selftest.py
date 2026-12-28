"""Check paint registration on a synthetic road with known lines. No footage, no GPU.

    python -m pipeline.groundtex.paint_selftest

Four fisheye lenses photograph a curved night road with an edge line, dashes, an arrow and a second line that really
shifts sideways by 0.5 m. The atlas is then built from slightly wrong poses (heading, position, pitch and roll) and a
front camera turned by 0.5 degrees, with GT_PAINT off and on. Exits non-zero when lines do not get straighter, when the
real shift is not kept, or when exact poses get worse.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from pipeline.common.cams import CAMS_4
from pipeline.common.rig import Camera

REPO = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 1280, 960
SECONDS, FPS, SPEED = 6.0, 10, 10.0
LENS = dict(front=(0, -3, 1.9, 0.0, 1.45, 1480), back=(180, -32, -0.9, 0.0, 0.95, 407),
            left_repeater=(148, -5, 2.5, 0.92, 0.9, 725), right_repeater=(-148, -5, 2.5, -0.92, 0.9, 725))
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
SHIFT = (34.0, 42.0, 0.5)  # the left line moves outwards by 0.5 m between these stations


def centre(x):
    return 1.2 * np.sin(x / 14)


def left_line(x):
    a, b, by = SHIFT
    return 1.75 + by * np.clip((x - a) / (b - a), 0, 1)


def road(x, y):
    """Grey code values, 0-255."""
    s = y - centre(x)
    paint = (np.abs(s + 1.75) < 0.07) | (np.abs(s - left_line(x)) < 0.07)
    paint |= (np.abs(s - 5.2) < 0.07) & (np.mod(x, 9) < 3)
    paint |= (np.abs(s) < 0.08) & (x > 24) & (x < 27)
    paint |= (np.abs(s) < 0.45 * (28.5 - x) / 1.5) & (x >= 27) & (x < 28.5)
    return np.where(paint, 175.0, 52 + 5 * np.sin(0.7 * x) * np.cos(0.5 * y))


def poses(t):
    x = SPEED * t
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = Rotation.from_euler("z", np.arctan(1.2 / 14 * np.cos(x / 14))[:, None]).as_matrix()
    T[:, 0, 3], T[:, 1, 3] = x, centre(x)
    return T


def rig(turn=0.0):
    cams = {}
    for name in CAMS_4:
        yaw, pitch, x, y, z, focal = LENS[name]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("ZY", [yaw + (turn if name == "front" else 0), -pitch], degrees=True).as_matrix() @ OPTICAL
        T[:3, 3] = x, y, z
        cams[name] = dict(width=WIDTH, height=HEIGHT, model="OPENCV_FISHEYE", params=[focal, focal, WIDTH / 2, HEIGHT / 2, 0, 0, 0, 0],
                          T_ego_cam=T.tolist(), time_offset_s=0.0, rs_readout_s=0.0, mask=f"masks/{name}.png")
    return dict(cameras=cams)


def photographs(root):
    for sub in ("calib/masks", "poses", "photo", "work/stitch-v2", "scene/road-stitched-v2", "data/drive/cams"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "scene/road-stitched-v2/map.json").write_text('{"tiles":[]}')
    frames = np.arange(int(SECONDS * FPS) + 1)
    n = len(CAMS_4)
    np.savez(root / "photo/stitched-ground-v2.npz", names=np.array(CAMS_4), sizes=np.tile([WIDTH, HEIGHT], (n, 1)), ns=np.zeros((1, n)),
             gain=np.zeros((1, n, 3)), shade=np.zeros((1, n, 33, 3)), epoch=np.zeros(1, int))
    (root / "work/stitch-v2/exposures.json").write_text(json.dumps({c: [dict(n=int(k), hold=False) for k in frames] for c in CAMS_4}))
    rng = np.random.default_rng(1)
    uv = np.stack(np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5), -1)
    body = poses(frames / FPS)
    for name, spec in rig()["cameras"].items():
        r = np.linalg.norm(uv - [WIDTH / 2, HEIGHT / 2], axis=-1) / spec["params"][0]
        cv.imwrite(str(root / "calib/masks" / f"{name}.png"), np.uint8(255 * (r < 1.45)))
        T = np.array(spec["T_ego_cam"])
        ray = np.nan_to_num(Camera(name, spec, root / "calib").unproject(uv)) @ T[:3, :3].T
        down = ray[..., 2] < -1e-3
        ego = T[:2, 3] + (-T[2, 3] / np.where(down, ray[..., 2], -1))[..., None] * ray[..., :2]
        hit = down & (np.linalg.norm(ego, axis=-1) < 45) & (r < 1.45)
        for folder in ("data/drive/frames", "masks/road"):
            (root / folder / name).mkdir(parents=True, exist_ok=True)
        (root / "data/drive/cams" / f"{name}.json").write_text(json.dumps([dict(n=int(k), t=k / FPS, ax=0.0) for k in frames]))
        for k, P in zip(frames, body):
            xy = ego[hit] @ P[:2, :2].T + P[:2, 3]
            im = np.full((HEIGHT, WIDTH), 6.0)
            im[hit] = road(xy[:, 0], xy[:, 1])
            im = cv.GaussianBlur(im, (0, 0), 0.7) + rng.normal(0, 2, im.shape)
            cv.imwrite(str(root / "data/drive/frames" / name / f"{k:06d}.jpg"), cv.merge([np.uint8(np.clip(im, 0, 255))] * 3))
            cv.imwrite(str(root / "masks/road" / name / f"{k:06d}.png"), np.uint8(255 * hit))


def believe(root, wrong):
    """What the pipeline is told about the car and the rig."""
    ts = np.arange(-50, int(SECONDS * 100) + 51) / 100
    T = poses(ts)
    if wrong:
        noise = gaussian_filter1d(np.random.default_rng(5).standard_normal((len(ts), 4)), 30, axis=0)
        noise *= [0.6, 0.15, 0.15, 0.10] / noise.std(0)  # heading, pitch, roll in degrees; sideways in metres
        T[:, :3, 3] += T[:, :3, 1] * noise[:, 3:]
        T[:, :3, :3] = T[:, :3, :3] @ Rotation.from_euler("zyx", noise[:, :3], degrees=True).as_matrix()
    np.savez(root / "poses/ego.npz", t=ts, T_world_ego=T)
    (root / "calib/rig.json").write_text(json.dumps(rig(0.5 if wrong else 0.0)))


MEASURE = """
import json, sys
import numpy as np
from pipeline.common.rig import Trajectory
from pipeline.groundtex import paint_eval as E
from pipeline.groundtex.paint_selftest import SPEED, centre, left_line
drawn = E.Drawn(sys.argv[1], sys.argv[2])
out = E.lines(drawn, Trajectory())
x = np.arange(12, 56, 0.04)
s = np.arange(-3, 3, 0.02)
slope = np.gradient(centre(x), x)
n = np.stack([-slope, np.ones_like(x)], 1) / np.hypot(slope, 1)[:, None]
rgba, _ = drawn.sample(np.stack([x, centre(x)], 1)[:, None] + s[None, :, None] * n[:, None])
marks = E.ridges(rgba, s)
def off(want):
    e = [min(((c - w) for c, _ in m if abs(c - w) < 0.4), key=abs, default=np.nan) for m, w in zip(marks, want)]
    return np.array(e)
left, right = off(left_line(x)), off(np.full_like(x, -1.75))
both = np.r_[left, right]
width = left[(x > 44)] - right[(x > 44)], left[(x < 32)] - right[(x < 32)]
out["truth_rms_cm"] = float(100 * np.sqrt(np.nanmean(both**2)))
out["found"] = float(np.isfinite(both).mean())
out["shift_error_cm"] = float(100 * abs(np.nanmedian(width[0]) - np.nanmedian(width[1])))
print(json.dumps(out))
"""


def score(root, on):
    env = dict(os.environ, PYTHONPATH=str(REPO), GT_PAINT="1" if on else "0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for k in ("RS", "RS_CAMS", "RS_HOLDOUT", "GT_FLATFIELD"):
        env.pop(k, None)
    with tempfile.TemporaryDirectory(dir=root) as d:
        env.update(GT_WORK=f"{d}/state", GT_OUT=f"{d}/atlas")
        subprocess.run([sys.executable, "-m", "pipeline.groundtex.atlas", "0", str(SECONDS)], cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)
        done = subprocess.run([sys.executable, "-c", MEASURE, f"{d}/atlas", f"{d}/state"], cwd=root, env=env, check=True, capture_output=True, text=True)
    return json.loads(done.stdout)


def main():
    result = {}
    with tempfile.TemporaryDirectory(prefix="paint-selftest-") as d:
        root = Path(d)
        photographs(root)
        for name, wrong in (("wrong poses", True), ("exact poses", False)):
            believe(root, wrong)
            for on in (False, True):
                r = result[name, on] = score(root, on)
                print(f"{name}, GT_PAINT={int(on)}: jump median {r['jump_cm']['median']} p90 {r['jump_cm']['p90']} cm, smear {r['smear_cm']['median']} cm, "
                      f"off the true line {r['truth_rms_cm']:.1f} cm rms, 0.5 m shift wrong by {r['shift_error_cm']:.1f} cm, found {r['found']:.3f}", flush=True)
    off, on, good, same = (result[k] for k in (("wrong poses", False), ("wrong poses", True), ("exact poses", False), ("exact poses", True)))
    rules = {
        "jumps at least halved": on["jump_cm"]["median"] <= 0.5 * off["jump_cm"]["median"] and on["jump_cm"]["p90"] <= 0.5 * off["jump_cm"]["p90"],
        "closer to the true lines": on["truth_rms_cm"] < off["truth_rms_cm"],
        "real sideways shift kept": on["shift_error_cm"] < 3 and same["shift_error_cm"] < 3,
        "no paint lost": on["found"] > off["found"] - 0.01 and same["found"] > good["found"] - 0.01,
        "exact poses left alone": same["truth_rms_cm"] < good["truth_rms_cm"] + 0.5,
    }
    failed = [k for k, ok in rules.items() if not ok]
    print("FAILED: " + "; ".join(failed) if failed else "all checks pass")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
