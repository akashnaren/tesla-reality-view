"""Data-free check of `--rig calibrate`: photograph an invented street with an invented rig and calibrate it.

No footage, weights or GPU. Needs Ceres and CMake; builds the solver if RIG_BA does not name one.

    python pipeline/calib/short_selftest.py [--keep DIR]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[2]
CAMS = ("front", "back", "left_repeater", "right_repeater")
SIZE = (1280, 960)
FPS, SPEED, LAG_S = 36.0, 8.0, 0.3
# Invented: heading, pitch and roll (deg), position (m), focal length (px), k1.
RIG = dict(
    front=(1.5, 2.0, 0.6, (1.80, 0.01, 1.42), 1540, -0.03),
    back=(178.5, 30.5, -0.8, (-0.93, -0.01, 1.03), 430, -0.01),
    left_repeater=(150.5, 6.5, 0.7, (2.46, 0.95, 0.97), 760, -0.02),
    right_repeater=(-146.5, 4.0, -0.5, (2.58, -0.93, 0.95), 700, -0.02),
)
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])


def true_rig():
    out = {}
    for c, (yaw, pitch, roll, pos, f, k1) in RIG.items():
        T = np.eye(4)
        T[:3, :3] = Rot.from_euler("ZYX", (yaw, pitch, roll), degrees=True).as_matrix() @ OPTICAL
        T[:3, 3] = pos
        out[c] = dict(
            model="OPENCV_FISHEYE",
            width=SIZE[0],
            height=SIZE[1],
            params=[f, f, SIZE[0] / 2 + 6, SIZE[1] / 2 - 5, k1, 0.0, 0.0, 0.0],
            T_ego_cam=T.tolist(),
            time_offset_s=0.0,
            rs_readout_s=0.0,
            mask=f"masks/{c}.png",
        )
    return out


def drive(metres, turn_deg):
    """Rear-axle path of an S-bend at constant speed."""
    t = np.arange(0, metres / SPEED, 1 / FPS)
    yaw = np.radians(turn_deg) * np.sin(2 * np.pi * t * SPEED / 90)
    step = SPEED / FPS
    x, y = np.cumsum(step * np.cos(yaw)), np.cumsum(step * np.sin(yaw))
    return t, x, y, yaw


def texture(seed, n=4096):
    """Speckle at several sizes, blurred copies for distant surfaces."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n), "f")
    for cells, weight in ((n, 0.6), (n // 4, 1.0), (n // 12, 1.0), (n // 40, 0.8)):
        out += weight * cv.resize(rng.standard_normal((cells, cells)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC)
    levels = [128 + 34 * out / out.std()]
    for _ in range(3):
        levels.append(cv.GaussianBlur(levels[-1], (0, 0), 2 ** len(levels)))
    return levels


class Street:
    """Speckled ground and house fronts on both sides of the path."""

    px_per_m = 90

    def __init__(self, x, y, yaw):
        rng = np.random.default_rng(4)
        self.ground, self.front = texture(1), texture(2)
        self.walls = []
        ds = SPEED / FPS
        for side in (1, -1):
            for s in np.arange(-40, len(x) * ds + 60, 7.0):
                i = int(np.clip(s / ds, 0, len(x) - 1))
                h = yaw[i]
                ahead = s - i * ds
                offset = side * rng.uniform(5.5, 10)
                centre = np.array([x[i], y[i]]) + ahead * np.array([np.cos(h), np.sin(h)])
                centre += offset * np.array([-np.sin(h), np.cos(h)])
                a = h + rng.uniform(-0.7, 0.7)
                self.walls.append(
                    (
                        centre,
                        np.array([np.cos(a), np.sin(a)]),
                        rng.uniform(2, 3.2),
                        rng.uniform(2.5, 6),
                        rng.uniform(0, 40, 2),
                    )
                )

    def sample(self, levels, u, v, dist, f):
        blur = np.clip(np.log2(np.maximum(dist, 0.1) * self.px_per_m / f), 0, 3).round().astype(int)
        out = np.zeros(u.shape, "f")
        for k in np.unique(blur):
            sel = blur == k
            uv = [(q[sel] * self.px_per_m).astype("f").reshape(-1, 1) % levels[0].shape[0] for q in (u, v)]
            tall = [np.array_split(q, max(1, len(q) // 30000 + 1)) for q in uv]
            out[sel] = np.concatenate(
                [cv.remap(levels[k], a, b, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP) for a, b in zip(*tall)]
            )[:, 0]
        return out

    def photograph(self, cam, rays, x, y, yaw):
        T = np.array(cam["T_ego_cam"])
        car = Rot.from_euler("z", yaw).as_matrix()
        O = car @ T[:3, 3] + [x, y, 0]
        d = rays @ (car @ T[:3, :3]).T.astype("f")
        f = cam["params"][0]
        near = np.full(len(d), 90.0, "f")
        image = np.full(len(d), 60.0, "f")
        with np.errstate(divide="ignore", invalid="ignore"):
            r = -O[2] / d[:, 2]
            hit = np.flatnonzero((r > 0) & (r < near))
            P = O[:2] + r[hit, None] * d[hit, :2]
            image[hit], near[hit] = self.sample(self.ground, P[:, 0], P[:, 1], r[hit], f), r[hit]
            for centre, along, half, height, shift in self.walls:
                if np.hypot(*(centre - O[:2])) > 70:
                    continue
                normal = np.array([-along[1], along[0]])
                r = float((centre - O[:2]) @ normal) / (d[:, :2] @ normal.astype("f"))
                s = (O[:2] - centre) @ along + r * (d[:, :2] @ along.astype("f"))
                z = O[2] + r * d[:, 2]
                hit = np.flatnonzero((r > 0.3) & (r < near) & (abs(s) < half) & (z > 0) & (z < height))
                if len(hit):
                    image[hit] = self.sample(self.front, s[hit] + shift[0], z[hit] + shift[1], r[hit], f)
                    near[hit] = r[hit]
        return np.clip(image, 0, 255).astype("uint8").reshape(SIZE[::-1])


def rays_of(cam):
    fx, fy, cx, cy, *k = cam["params"]
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5)
    uv = np.stack((u, v), -1).reshape(-1, 1, 2)
    d = cv.fisheye.undistortPoints(uv, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(k))[:, 0]
    d = np.column_stack((d, np.ones(len(d))))
    return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype("f")


class Workspace:
    """The folders the runner gives its calibration stage: an installation and one drive's workspace."""

    def __init__(self, root, solver, metres=112, turn_deg=22):
        self.install, self.work = root / "install", root / "work"
        (self.install / "work/calib/build").mkdir(parents=True)
        (self.install / "pipeline").symlink_to(REPO / "pipeline")
        (self.install / "work/calib/build/rig_ba").symlink_to(solver)
        data = self.work / "data/drive"
        (data / "cams").mkdir(parents=True)
        (self.work / "pipeline").symlink_to(REPO / "pipeline")
        t, x, y, yaw = drive(metres, turn_deg)
        self.path = x, y, yaw
        # Like the car's: the heading arrives late, and the logged path is integrated along it.
        late = np.interp(t - LAG_S, t, yaw)
        step = SPEED / FPS
        np.savez(
            data / "timeline.npz",
            t=t,
            x=np.cumsum(step * np.cos(late)),
            y=np.cumsum(step * np.sin(late)),
            yaw=late,
            speed=np.full(len(t), SPEED),
        )
        (data / "meta.json").write_text(json.dumps(dict(cams=CAMS, sizes={c: SIZE for c in CAMS})))
        for c in CAMS:
            (data / f"cams/{c}.json").write_text(json.dumps([dict(n=n, t=float(q)) for n, q in enumerate(t)]))
            (data / "frames" / c).mkdir(parents=True)

    def install_rig(self, cameras):
        (self.install / "calib/masks").mkdir(parents=True, exist_ok=True)
        (self.install / "calib/rig.json").write_text(json.dumps(dict(source="installed", cameras=cameras)))
        for c in CAMS:
            cv.imwrite(str(self.install / f"calib/masks/{c}.png"), np.full(SIZE[::-1], 255, "uint8"))

    def python(self, code, mode="calibrate"):
        env = dict(
            os.environ,
            RS=str(self.work),
            RS_INSTALL=str(self.install),
            RUN_RIG=mode,
            PYTHONPATH=f"{REPO}:{REPO}/pipeline/run:{REPO}/pipeline/calib",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        return subprocess.run([sys.executable, "-c", code], cwd=self.work, env=env, capture_output=True, text=True)

    def calibrate(self, mode="calibrate", patch=""):
        """The runner's own calibration stage. Returns its receipt, the rig it wrote, and what it printed."""
        rig = self.work / "calib/rig.json"
        rig.unlink(missing_ok=True)
        done = self.python(f"import calibration, short\n{patch}\ncalibration.run()", mode)
        receipt = self.work / "work/calib/verification.json"
        if not receipt.exists():
            raise AssertionError(done.stdout[-3000:] + done.stderr[-3000:])
        return (
            json.loads(receipt.read_text()),
            json.loads(rig.read_text()) if rig.exists() else None,
            done.stdout + done.stderr,
        )

    def photograph(self, cameras):
        picked = self.python("import json, short; print(json.dumps([f['ns'] for f in short.select()]))")
        if picked.returncode:
            raise AssertionError(picked.stderr[-3000:])
        street = Street(*self.path)
        rays = {c: rays_of(cameras[c]) for c in CAMS}

        def shoot(job):
            c, n = job
            image = street.photograph(cameras[c], rays[c], *(q[n] for q in self.path))
            noise = np.random.default_rng(n).normal(0, 2, image.shape)
            image = np.clip(image + noise, 0, 255).astype("uint8")
            cv.imwrite(str(self.work / f"data/drive/frames/{c}/{n:06d}.jpg"), image, [cv.IMWRITE_JPEG_QUALITY, 92])

        jobs = sorted({(c, n) for ns in json.loads(picked.stdout.splitlines()[-1]) for c, n in zip(CAMS, ns)})
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(shoot, jobs))
        return len(jobs)


def look(cam, step=8):
    n = np.arange(SIZE[0] * SIZE[1]).reshape(SIZE[::-1])[120:-120:step, 160:-160:step].ravel()
    return rays_of(cam)[n] @ np.array(cam["T_ego_cam"])[:3, :3].T


def off_by(found, truth):
    out = {}
    for c in CAMS:
        p, q = found[c], truth[c]
        cosine = (look(p) * look(q)).sum(1).clip(-1, 1)
        out[c] = dict(
            focal_pct=100 * abs(p["params"][0] / q["params"][0] - 1),
            aim_deg=float(np.degrees(np.median(np.arccos(cosine)))),
            position_cm=100 * float(np.linalg.norm(np.array(p["T_ego_cam"])[:3, 3] - np.array(q["T_ego_cam"])[:3, 3])),
        )
    return out


def check(ok, text):
    print(("ok    " if ok else "FAIL  ") + text, flush=True)
    if not ok:
        raise SystemExit(1)


def solver(root):
    if os.getenv("RIG_BA"):
        return Path(os.environ["RIG_BA"]).resolve()
    build = root / "build"
    subprocess.run(
        ["cmake", "-S", str(REPO / "pipeline/calib"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(["cmake", "--build", str(build), "-j"], check=True, stdout=subprocess.DEVNULL)
    return build / "rig_ba"


def short_drive(root, ba, truth):
    ws = Workspace(root / "short", ba, metres=70)
    receipt, rig, said = ws.calibrate()
    check(
        receipt["selected"] == "nominal" and rig and "nominal" in rig["source"],
        "short drive, nothing installed: nominal rig",
    )
    check(
        "WARNING" in said and "it needs" in said and "not a measurement of this car" in said,
        "the message gives the reason and the risk",
    )
    check(all((ws.work / f"calib/masks/{c}.png").is_file() for c in CAMS), "body masks are written with it")
    ws.install_rig(truth)
    receipt, rig, said = ws.calibrate()
    check(
        receipt["selected"] == "installed" and rig["cameras"] == truth,
        "short drive with a rig installed: that rig, unchanged",
    )
    receipt, rig, _ = ws.calibrate(mode="stored")
    check(
        receipt["selected"] == "stored" and rig == json.loads((ws.install / "calib/rig.json").read_text()),
        "`stored` still copies the installed rig",
    )


def dark_camera(root, ba):
    ws = Workspace(root / "dark", ba)
    for c in CAMS:
        image = np.zeros(SIZE[::-1], "uint8")
        if c != "left_repeater":
            image = np.random.default_rng(3).integers(0, 255, SIZE[::-1], "uint8")
        cv.imwrite(str(ws.work / f"{c}.jpg"), image)
        for n in range(len(ws.path[0])):
            (ws.work / f"data/drive/frames/{c}/{n:06d}.jpg").symlink_to(ws.work / f"{c}.jpg")
    receipt, _, _ = ws.calibrate()
    reason = receipt["calibration"]["reason"]
    check(
        receipt["selected"] == "nominal" and reason.startswith("left_repeater: nothing to track"),
        f"dark camera is named: {reason}",
    )


def full_drive(root, ba, truth):
    ws = Workspace(root / "full", ba)
    print(f"      rendered {ws.photograph(truth)} images; solving", flush=True)
    receipt, rig, said = ws.calibrate()
    print("      " + "\n      ".join(said.strip().splitlines()[-6:]))
    check(receipt["selected"] == "calibrated", "a turning drive calibrates itself")
    for c, e in off_by(rig["cameras"], truth).items():
        text = f"{c}: focal {e['focal_pct']:.2f}%, aim {e['aim_deg']:.2f} deg, position {e['position_cm']:.0f} cm off"
        check(e["focal_pct"] < 2 and e["aim_deg"] < 0.5 and e["position_cm"] < 20, text)
    # The same frames, but pretend the solve was not trusted: a fallback now has evidence to answer to.
    distrust = "short.calibrate = lambda: (None, dict(reason='test', frames=1))"
    ws.install_rig(truth)
    receipt, _, _ = ws.calibrate(patch=distrust)
    check(receipt["selected"] == "installed", "a correct installed rig passes the held-out check")
    wrong = json.loads(json.dumps(truth))
    for q in wrong.values():
        q["params"][0] *= 1.25
        q["params"][1] *= 1.25
    ws.install_rig(wrong)
    receipt, rig, said = ws.calibrate(patch=distrust)
    check("installed rig does not fit this drive" in said, "a wrong installed rig is refused")
    check(receipt["selected"] is None and rig is None and "No usable rig" in said, "the run stops when nothing fits")
    small = json.loads(json.dumps(truth))
    for q in small.values():
        for row in q["T_ego_cam"][:3]:
            row[3] *= 0.9
    ws.install_rig(small)
    _, _, said = ws.calibrate(patch=distrust)
    check("installed rig does not fit this drive: scale off by -1" in said, "a rig drawn 10% too small is refused")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", type=Path, help="write the workspaces here instead of a temporary folder")
    keep = ap.parse_args().keep
    with tempfile.TemporaryDirectory() as tmp:
        root = (keep or Path(tmp)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        ba, truth = solver(root), true_rig()
        short_drive(root, ba, truth)
        dark_camera(root, ba)
        full_drive(root, ba, truth)
    print("PASS")
