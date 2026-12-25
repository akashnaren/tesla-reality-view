"""Data-free regression check for the ground atlas on a synthetic four-camera road.

It renders fisheye JPEGs of an analytic road, writes the inputs `pipeline.groundtex.atlas` reads, runs that
unchanged command line with GT_FLATFIELD off and on, and scores the exported tiles against the known road.
The numbers are SYNTHETIC: they show that the code removes what was injected, not how a real drive looks.

    python -m pipeline.groundtex.flat_eval --out /tmp/flat-eval

Needs numpy, scipy, OpenCV and Pillow; no GPU and no footage. Exits non-zero when a gate in `failures` trips.
"""

import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial.transform import Rotation

from pipeline.common.cams import CAMS_4
from pipeline.common.rig import Camera

REPO = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 1280, 960
SECONDS, FPS, SPEED = 8.0, 10, 10.0
# HW3 Model Y priors, as in pipeline/calib/solve.py
YAW = dict(front=0, back=180, left_repeater=148, right_repeater=-148)
PITCH = dict(front=-3, back=-32, left_repeater=-5, right_repeater=-5)
POSITION = dict(
    front=(1.94, 0.0, 1.48),
    back=(-0.92, 0.0, 0.98),
    left_repeater=(2.53, 0.92, 0.92),
    right_repeater=(2.53, -0.92, 0.92),
)
FOCAL = dict(front=1480, back=407, left_repeater=725, right_repeater=725)
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
# linear RGB exposure and white balance of each lens relative to the front camera
LENS = dict(
    front=(1.0, 1.0, 1.0),
    back=(0.75, 0.82, 1.0),
    left_repeater=(1.3, 1.1, 0.86),
    right_repeater=(0.8, 0.95, 1.12),
)
SCENARIOS = dict(
    night_curve=dict(curve=1.5, night=True),
    night_straight=dict(curve=0.0, night=True),
    night_pose_error=dict(curve=1.5, night=True, tilt_error_deg=0.3),
    even_light=dict(curve=1.5, night=False),
)


class Road:
    def __init__(self, curve):
        self.curve = curve
        rng = np.random.default_rng(7)
        self.pitch, self.origin = 0.04, np.array([-60.0, -30.0])
        shape = (int(60 / self.pitch), int(200 / self.pitch))
        noise = np.zeros(shape, "f")
        for sigma, amp in [(1.0, 0.08), (6.0, 0.07), (30.0, 0.08)]:
            n = cv.GaussianBlur(rng.standard_normal(shape).astype("f"), (0, 0), sigma)
            noise += amp * n / n.std()
        self.noise = 1 + noise

    def centre(self, x):
        return self.curve * np.sin(x / 14)

    def albedo(self, x, y):
        s = y - self.centre(x)
        grain = map_coordinates(
            self.noise,
            [(y - self.origin[1]) / self.pitch, (x - self.origin[0]) / self.pitch],
            order=1,
            mode="reflect",
        )
        a = np.where(abs(s) > 7, 0.22, 0.12)
        a = np.where(abs(abs(s) - 0.8) < 0.3, a * 0.86, a)
        a = a * np.clip(grain, 0.6, 1.4)
        for x0, x1, s0, s1 in [(18, 23, -1.2, 0.2), (41, 44, 2.4, 4.4), (57, 66, -6, -3)]:
            a = np.where((x > x0) & (x < x1) & (s > s0) & (s < s1), a * 0.65, a)
        rgb = np.repeat(a[..., None], 3, -1)
        white = (abs(s - 1.75) < 0.07) | ((abs(s + 1.75) < 0.07) & (np.mod(x, 9) < 3))
        rgb[white] = 0.62
        yellow = (abs(s - 5.25) < 0.06) | (abs(s - 5.48) < 0.06)
        rgb[yellow] = (0.55, 0.40, 0.08)
        light = np.ones_like(x)
        for px, py in [(14, 8), (43, -8), (72, 8)]:
            light += 0.6 * np.exp(-((x - px) ** 2 + (y - py) ** 2) / 72)
        return rgb * light[..., None]

    def code(self, x, y):
        """Road colour as evenly lit camera code values."""
        return 255 * np.clip(0.55 * self.albedo(x, y), 0, 1) ** (1 / 2.2)


def pose(road, t):
    x = SPEED * t
    yaw = np.arctan(road.curve / 14 * np.cos(x / 14))
    T = np.tile(np.eye(4), np.shape(t) + (1, 1))
    T[..., :3, :3] = Rotation.from_euler("z", np.reshape(yaw, (-1, 1))).as_matrix().reshape(np.shape(t) + (3, 3))
    T[..., 0, 3], T[..., 1, 3] = x, road.centre(x)
    return T


def rig_spec():
    cams = {}
    for name in CAMS_4:
        rot = Rotation.from_euler("ZY", [YAW[name], -PITCH[name]], degrees=True)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rot.as_matrix() @ OPTICAL, POSITION[name]
        cams[name] = dict(
            width=WIDTH,
            height=HEIGHT,
            model="OPENCV_FISHEYE",
            params=[FOCAL[name], FOCAL[name], WIDTH / 2, HEIGHT / 2, 0, 0, 0, 0],
            T_ego_cam=T.tolist(),
            time_offset_s=0.0,
            rs_readout_s=0.0,
            mask=f"masks/{name}.png",
        )
    return dict(cameras=cams)


def build(root, road, night, tilt_error_deg=0.0):
    spec = rig_spec()
    for sub in ["calib/masks", "poses", "photo", "work/stitch-v2", "scene/road-stitched-v2"]:
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "calib/rig.json").write_text(json.dumps(spec))
    (root / "scene/road-stitched-v2/map.json").write_text('{"tiles":[]}')

    ts = np.arange(-50, int(SECONDS * 100) + 51) / 100
    poses = pose(road, ts)
    if tilt_error_deg:
        # the pipeline is told slightly wrong pitch and roll; the images come from the true poses
        wobble = gaussian_filter1d(np.random.default_rng(3).standard_normal((len(ts), 2)), 25, axis=0)
        wobble *= tilt_error_deg / wobble.std(0)
        tilt = Rotation.from_euler("yx", wobble, degrees=True).as_matrix()
        poses[:, :3, :3] = poses[:, :3, :3] @ tilt
    np.savez(root / "poses/ego.npz", t=ts, T_world_ego=poses)
    ns = np.arange(int(SECONDS * FPS) + 1)
    np.savez(
        root / "photo/stitched-ground-v2.npz",
        names=np.array(CAMS_4),
        sizes=np.tile([WIDTH, HEIGHT], (len(CAMS_4), 1)),
        ns=np.zeros((1, len(CAMS_4))),
        gain=np.zeros((1, len(CAMS_4), 3)),
        shade=np.zeros((1, len(CAMS_4), 33, 3)),
        epoch=np.zeros(1, int),
    )
    (root / "work/stitch-v2/exposures.json").write_text(
        json.dumps({c: [dict(n=int(n), hold=False) for n in ns] for c in CAMS_4})
    )

    rng = np.random.default_rng(11)
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    uv = np.stack((u, v), -1)
    for name, c in spec["cameras"].items():
        (root / "calib/masks" / f"{name}.png").parent.mkdir(exist_ok=True)
        r = np.linalg.norm(uv - [WIDTH / 2, HEIGHT / 2], axis=-1) / FOCAL[name]
        cv.imwrite(str(root / "calib/masks" / f"{name}.png"), np.uint8(255 * (r < 1.45)))
        cam = Camera(name, c, root / "calib")
        T = np.array(c["T_ego_cam"])
        rays = cam.unproject(uv) @ T[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            dist = -T[2, 3] / rays[..., 2]
        ego = T[:2, 3] + dist[..., None] * rays[..., :2]
        hit = (rays[..., 2] < -1e-3) & (np.linalg.norm(ego - T[:2, 3], axis=-1) < 45) & (r < 1.45)
        xe, ye = ego[hit, 0], ego[hit, 1]
        if night:
            lamp = 0.30 + 1.8 * np.exp(-((xe - 9) ** 2 / 72 + ye**2 / 24))
            lens = np.array(LENS[name]) * np.clip(1 - 0.3 * r[hit] ** 2, 0.3, 1)[:, None]
            tail = 1.5 * np.exp(-((xe + 3) ** 2 / 12 + ye**2 / 8))
            lens = lamp[:, None] * lens * np.stack((1 + tail, 0 * tail + 1, 0 * tail + 1), 1)
        else:
            lens = np.ones((len(xe), 3))

        for folder in ["data/drive/frames", "masks/road"]:
            (root / folder / name).mkdir(parents=True, exist_ok=True)
        (root / "data/drive/cams").mkdir(parents=True, exist_ok=True)
        (root / "data/drive/cams" / f"{name}.json").write_text(
            json.dumps([dict(n=int(n), t=n / FPS, ax=0.0) for n in ns])
        )
        for n in ns:
            P = pose(road, n / FPS)
            world = np.stack((xe, ye), 1) @ P[:2, :2].T + P[:2, 3]
            x, y = world[:, 0].astype("f")[None], world[:, 1].astype("f")[None]
            linear = road.albedo(x, y)[0] * lens * 0.55
            im = np.full((HEIGHT, WIDTH, 3), 8.0, "f")
            im[hit] = 255 * np.clip(linear, 0, 1) ** (1 / 2.2)
            im = cv.GaussianBlur(im, (0, 0), 0.7) + rng.normal(0, 1.5, im.shape)
            cv.imwrite(
                str(root / "data/drive/frames" / name / f"{n:06d}.jpg"),
                np.uint8(np.clip(im[:, :, ::-1] + 0.5, 0, 255)),
                [cv.IMWRITE_JPEG_QUALITY, 90],
            )
            cv.imwrite(str(root / "masks/road" / name / f"{n:06d}.png"), np.uint8(255 * hit))


def run_atlas(root, variant, workers):
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO),
        GT_WORK=f"work/{variant}",
        GT_OUT=f"scene/{variant}/ground",
        GT_FLATFIELD="1" if variant == "flatfield" else "0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    env.pop("RS", None)
    env.pop("RS_CAMS", None)
    for d in [root / env["GT_WORK"], root / env["GT_OUT"]]:
        shutil.rmtree(d, ignore_errors=True)
    subprocess.run(
        [sys.executable, "-m", "pipeline.groundtex.atlas", "0", str(SECONDS), "--workers", str(workers)],
        cwd=root,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )


class Atlas:
    """The exported tiles, resampled on the 4 cm ownership grid with the id of the source observation."""

    def __init__(self, root, variant, box):
        cell, side = 0.04, 256
        x0, y0, x1, y1 = box
        self.x = x0 + (np.arange(int((x1 - x0) / cell)) + 0.5) * cell
        self.y = y0 + (np.arange(int((y1 - y0) / cell)) + 0.5) * cell
        shape = (len(self.y), len(self.x))
        self.rgb = np.zeros(shape + (3,), "f")
        self.id = np.zeros(shape, int)
        folder = root / f"scene/{variant}/ground"
        ix = np.floor(self.x / cell).astype(int)
        iy = np.floor(self.y / cell).astype(int)
        for tile in json.loads((folder / "ground.json").read_text())["tiles"]:
            i, j = map(int, tile["id"].split("_"))
            cols, rows = np.flatnonzero(ix // side == i), np.flatnonzero(iy // side == j)
            if not len(cols) or not len(rows):
                continue
            im = np.array(Image.open(folder / tile["texture"]).convert("RGBA"))
            state = np.load(root / f"work/{variant}/state/{i}_{j}.npy")
            at = lambda v, lo: (
                np.floor((v - lo) / tile["texelSize"] + tile["gutter"]).astype(int)
            )
            tex = im[np.ix_(at(self.y[rows], tile["bounds"][1]), at(self.x[cols], tile["bounds"][0]))]
            ids = state["id"][np.ix_(iy[rows] - j * side, ix[cols] - i * side)]
            opaque = tex[..., 3] >= 250
            self.rgb[np.ix_(rows, cols)] = tex[..., :3] * opaque[..., None]
            self.id[np.ix_(rows, cols)] = ids * opaque
        self.observations = json.loads((root / f"work/{variant}/observations.json").read_text())


def luma(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])


def score(atlas, road, mask):
    xx, yy = np.meshgrid(atlas.x, atlas.y)
    truth = road.code(xx.astype("f"), yy.astype("f"))
    s = yy - road.centre(xx)
    scale = np.median(atlas.rgb[mask] / np.maximum(truth[mask], 1), axis=0)
    error = 100 * (atlas.rgb / np.maximum(truth * scale, 1) - 1)
    le = 100 * (luma(atlas.rgb) / np.maximum(luma(truth * scale), 1) - 1)

    jumps = {True: [], False: []}
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = list(a)
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        both = mask[a] & mask[b]
        cross = atlas.id[a] != atlas.id[b]
        step = np.abs(le[a] - le[b])
        for key in jumps:
            jumps[key].append(step[both & (cross == key)])
    seam, inner = (float(np.concatenate(jumps[k]).mean()) for k in (True, False))

    asphalt = mask & (abs(abs(s) - 1.75) > 0.3) & (abs(s - 5.36) > 0.4)
    bands = []
    bins = ((xx - atlas.x[0]) / 0.25).astype(int)
    for lo, hi in [(-6.5, -2.5), (-1.3, 1.3), (2.2, 4.8)]:
        sel = asphalt & (s > lo) & (s < hi)
        count = np.bincount(bins[sel], minlength=bins.max() + 1)
        profile = np.bincount(bins[sel], le[sel], minlength=bins.max() + 1)
        profile = (profile / np.maximum(count, 1))[count > 20]
        trend = np.convolve(np.pad(profile, 8, "edge"), np.ones(17) / 17, "valid")
        bands.append(float(np.std(profile - trend)))

    cams = np.array(["", *(o["cam"] for o in atlas.observations)])[atlas.id]
    levels = [
        float(np.median((luma(atlas.rgb) / luma(truth * scale))[asphalt & (cams == c)]))
        for c in CAMS_4
        if (asphalt & (cams == c)).sum() > 2000
    ]

    paint = mask & (abs(s - 1.75) < 0.04)
    beside = mask & (abs(abs(s - 1.75) - 0.4) < 0.15)
    contrast = lambda im: np.median(luma(im)[paint]) / np.median(luma(im)[beside])
    return dict(
        error_pct=float(np.abs(error)[mask].mean()),
        seam_step_pct=seam,
        step_within_source_pct=inner,
        banding_pct=float(np.mean(bands)),
        camera_spread_pct=100 * (max(levels) - min(levels)),
        paint_contrast_pct=float(100 * contrast(atlas.rgb) / contrast(truth)),
        covered_m2=float(mask.sum() * 0.04**2),
    )


def picture(path, atlases, road):
    """Top view, driving direction up: without correction, with it, and the evenly lit truth."""
    base = atlases["baseline"]
    xx, yy = np.meshgrid(base.x, base.y)
    truth = road.code(xx.astype("f"), yy.astype("f"))
    seen = base.id > 0
    truth = truth * np.median(base.rgb[seen] / np.maximum(truth[seen], 1), axis=0)
    panels = []
    for label, rgb in [
        ("baseline", base.rgb),
        ("GT_FLATFIELD=1", atlases["flatfield"].rgb),
        ("synthetic truth", truth * seen[..., None]),
    ]:
        im = np.uint8(np.clip(rgb, 0, 255))[:, ::-1, ::-1].transpose(1, 0, 2)
        im = cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        head = np.zeros((28, im.shape[1], 3), "uint8")
        cv.putText(head, label, (6, 19), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv.LINE_AA)
        panels += [np.vstack((head, im)), np.full((im.shape[0] + 28, 8, 3), 255, "uint8")]
    im = np.hstack(panels[:-1])
    foot = np.zeros((26, im.shape[1], 3), "uint8")
    cv.putText(foot, "SYNTHETIC road, not a drive", (6, 18), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv.LINE_AA)
    cv.imwrite(str(path), np.vstack((im, foot)))


def failures(name, night, before, after):
    """Regression gate on what the flat field must do, and must not do, on this synthetic road."""
    rules = [
        ("coverage kept", after["covered_m2"] >= 0.995 * before["covered_m2"]),
        ("paint contrast kept", abs(after["paint_contrast_pct"] - before["paint_contrast_pct"]) < 3),
    ]
    if night:
        rules += [
            (key + " cut by 20 %", after[key] <= 0.8 * before[key])
            for key in ("error_pct", "seam_step_pct")
        ]
    else:
        rules.append(("evenly lit road left alone", after["error_pct"] <= before["error_pct"] + 0.25))
    return [f"{name}: {what}" for what, ok in rules if not ok]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("flat-eval"))
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--keep", type=Path, help="render into this folder and reuse it on the next run")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report, failed = {}, []
    box = (8.0, -8.0, 72.0, 8.0)
    for name in a.scenarios:
        cfg = SCENARIOS[name]
        road = Road(cfg["curve"])
        with tempfile.TemporaryDirectory(prefix="flat-eval-") as tmp:
            root = a.keep.resolve() / name if a.keep else Path(tmp)
            if not (root / "built").exists():
                build(root, road, cfg["night"], cfg.get("tilt_error_deg", 0.0))
                (root / "built").touch()
            atlases = {}
            for variant in ["baseline", "flatfield"]:
                run_atlas(root, variant, a.workers)
                atlases[variant] = Atlas(root, variant, box)
            common = (atlases["baseline"].id > 0) & (atlases["flatfield"].id > 0)
            report[name] = {v: score(x, road, common) for v, x in atlases.items()}
            for v, x in atlases.items():
                seen = x.id > 0
                report[name][v]["mean_luma"] = float(luma(x.rgb)[seen].mean())
            for v, x in atlases.items():
                report[name][v]["covered_m2"] = float((x.id > 0).sum() * 0.04**2)
            report[name]["solver"] = json.loads((root / "work/flatfield/flatfield.json").read_text())
            picture(a.out / f"{name}.png", atlases, road)
        print(name, flush=True)
        for key in report[name]["baseline"]:
            print(f"  {key:22s} {report[name]['baseline'][key]:9.3f} -> {report[name]['flatfield'][key]:9.3f}")
        failed += failures(name, cfg["night"], report[name]["baseline"], report[name]["flatfield"])
    (a.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    if failed:
        sys.exit("FAILED " + "; ".join(failed))
    print("all gates passed")


if __name__ == "__main__":
    main()
