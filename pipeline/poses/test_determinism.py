"""Pose-stage determinism on a synthetic drive. No footage, GPS dump, or Mac render.

    python -m pipeline.poses.test_determinism
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.common.cams import CAMS_4
from pipeline.common.epipolar import epipolar_inliers, pair_seed
from pipeline.common.rig import Camera
from pipeline.common.stage_hashes import (
    hash_file,
    hash_npz,
    hash_tree,
    record_poses,
    snapshot_alignment_inputs,
)
from pipeline.poses.wide import flann_index, flann_ratio

REPO = Path(__file__).resolve().parents[2]
SIZE = (640, 480)
FPS, SECONDS, SPEED = 12, 8.0, 3.0
LENS = dict(
    front=(0, -3, 1.9, 0, 1.45, 420),
    back=(180, -32, -0.9, 0, 0.95, 260),
    left_repeater=(148, -3, 2.4, 0.9, 0.8, 320),
    right_repeater=(-148, -3, 2.4, -0.9, 0.8, 320),
)
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def texture(xy):
    """Smooth unique blobs plus paint so both LK and SIFT have corners."""
    x, y = xy[..., 0], xy[..., 1]
    value = 70 + 35 * np.sin(0.9 * x) * np.cos(0.7 * y)
    rng = np.random.default_rng(11)
    for _ in range(80):
        cx, cy, rad, amp = rng.uniform(-2, 30), rng.uniform(-6, 6), rng.uniform(0.18, 0.55), rng.uniform(-70, 90)
        value = value + amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * rad * rad))
    paint = (np.abs(np.abs(y) - 1.7) < 0.10) & (np.mod(x, 2.4) < 1.2)
    return np.where(paint, 220.0, value)


def build(root):
    root = Path(root)
    for folder in ("calib/masks", "data/drive/cams", "work/poses", "poses"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    spec = {}
    for name, (yaw, pitch, x, y, z, focal) in LENS.items():
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("ZY", [yaw, -pitch], degrees=True).as_matrix() @ OPTICAL
        transform[:3, 3] = x, y, z
        spec[name] = dict(
            width=SIZE[0],
            height=SIZE[1],
            model="OPENCV_FISHEYE",
            params=[focal, focal, 320, 240, 0, 0, 0, 0],
            T_ego_cam=transform.tolist(),
            time_offset_s=0.0,
            rs_readout_s=0.0,
            mask=f"masks/{name}.png",
        )
        cv.imwrite(str(root / f"calib/masks/{name}.png"), np.full(SIZE[::-1], 255, "B"))
    (root / "calib/rig.json").write_text(json.dumps(dict(cameras=spec)))
    t = np.arange(0, SECONDS, 1 / FPS)
    zeros = np.zeros_like(t)
    np.savez(
        root / "data/drive/timeline.npz",
        t=t,
        x=t * SPEED,
        y=zeros,
        yaw=zeros,
        speed=zeros + SPEED,
        gps_x=t * SPEED,
        gps_y=zeros,
    )
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5)
    for name in CAMS_4:
        cam = Camera(name, spec[name], root / "calib")
        (root / "data/drive/frames" / name).mkdir(parents=True, exist_ok=True)
        ray = np.nan_to_num(cam.unproject(np.stack([u, v], -1))) @ cam.T_ego_cam[:3, :3].T
        down = ray[..., 2] < -0.02
        reach = np.where(down, cam.T_ego_cam[2, 3] / np.where(down, -ray[..., 2], 1), 0)
        ego = cam.T_ego_cam[:2, 3] + reach[..., None] * ray[..., :2]
        rows = []
        for n, stamp in enumerate(t):
            grey = np.where(down, texture(ego + [stamp * SPEED, 0]), 18.0)
            image = np.repeat(np.uint8(np.clip(grey, 0, 255))[..., None], 3, 2)
            cv.imwrite(
                str(root / f"data/drive/frames/{name}/{n:06d}.jpg"),
                image,
                [cv.IMWRITE_JPEG_QUALITY, 95],
            )
            rows.append(dict(n=n, t=float(stamp)))
        (root / f"data/drive/cams/{name}.json").write_text(json.dumps(rows))


def compile_ba(root):
    build_dir = Path(root) / "work/poses/build"
    subprocess.run(
        ["cmake", "-S", str(REPO / "pipeline/poses"), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "-j2"],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def run_poses(root):
    env = dict(os.environ, RS=str(root), PYTHONPATH=str(REPO), RS_CAMS="4")
    for stage in ("tracks", "wide", "causal", "offline"):
        subprocess.run(
            [sys.executable, "-u", "-m", f"pipeline.poses.{stage}"],
            cwd=root,
            env=env,
            check=True,
        )
    for name in ("ego", "ego_causal"):
        shutil.copy2(root / f"poses/{name}.npz", root / f"poses/{name}_v1.npz")
    cwd = Path.cwd()
    try:
        os.chdir(root)
        hashes = record_poses()
    finally:
        os.chdir(cwd)
    hashes["cross_tracks"] = hash_npz(root / "work/poses/cross-tracks.npz")
    hashes["offline_poses"] = hash_npz(root / "poses/ego_v1.npz")
    hashes["offline_fit"] = hash_npz(root / "work/poses/offline-fit.npz")
    hashes["offline_pose_arrays"] = npz_array_digests(root / "poses/ego_v1.npz")
    hashes["offline_fit_arrays"] = npz_array_digests(root / "work/poses/offline-fit.npz")
    return hashes


def npz_array_digests(path):
    path = Path(path)
    digests = {}
    with np.load(path) as bundle:
        for key in sorted(bundle.files):
            array = np.ascontiguousarray(bundle[key])
            digest = hashlib.sha256()
            digest.update(key.encode())
            digest.update(str(array.dtype).encode())
            digest.update(np.asarray(array.shape, np.int64).tobytes())
            digest.update(array.tobytes())
            digests[key] = digest.hexdigest()
    return digests


def differing_npz_arrays(first, second):
    keys = sorted(set(first) | set(second))
    return [key for key in keys if first.get(key) != second.get(key)]


# Cross-camera landmark count from main's FLANN matcher on this fixture.
PRE_CHANGE_CROSS_LANDMARKS = 326


class MatchingDeterminism(unittest.TestCase):
    def test_seeded_flann_ratio_is_repeatable(self):
        rng = np.random.default_rng(4)
        train = rng.random((80, 128), dtype=np.float32)
        query = train[:40] + rng.normal(0, 0.01, (40, 128)).astype(np.float32)
        first = flann_ratio(query, flann_index(train, pair_seed(3)), 0.75, 20)
        second = flann_ratio(query, flann_index(train, pair_seed(3)), 0.75, 20)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertGreater(len(first[0]), 8)

    def test_seeded_magsac_is_repeatable_across_threads(self):
        rng = np.random.default_rng(2)
        points = rng.uniform([-4, -2, 6], [4, 2, 20], (70, 3))
        view = lambda q: (420 * q[:, :2] / q[:, 2:] + [320, 240]).astype("f")
        a = view(points) + rng.normal(0, 0.8, (70, 2)).astype("f")
        b = view(points + [0.35, 0.05, -0.8]) + rng.normal(0, 0.8, (70, 2)).astype("f")
        b[:10] = rng.random((10, 2)).astype("f") * [640, 480]
        seed = pair_seed(3, 11)
        first = epipolar_inliers(a, b, 3, 0.996, 650, seed=seed)
        second = epipolar_inliers(a, b, 3, 0.996, 650, seed=seed)
        self.assertIsNotNone(first)
        np.testing.assert_array_equal(first, second)


class PoseStageDeterminism(unittest.TestCase):
    def test_differing_pose_arrays_are_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.npz"
            second = Path(tmp) / "second.npz"
            np.savez(first, T_world_ego=np.zeros(2), sigma_pos=np.ones(2), sigma_rot=np.zeros(2))
            np.savez(second, T_world_ego=np.zeros(2), sigma_pos=np.ones(2) + 1e-15, sigma_rot=np.zeros(2))
            self.assertEqual(
                differing_npz_arrays(npz_array_digests(first), npz_array_digests(second)),
                ["sigma_pos"],
            )

    def test_pose_stage_twice_same_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(root)
            compile_ba(root)
            first = run_poses(root)
            for path in (
                root / "work/poses",
                root / "poses",
            ):
                for child in path.iterdir():
                    if child.name == "build":
                        continue
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
            second = run_poses(root)
            landmarks = len(np.unique(np.load(root / "work/poses/cross-tracks.npz")["id"]))
        self.assertIsNotNone(first["cross_tracks"])
        self.assertIsNotNone(first["offline_poses"])
        self.assertLessEqual(
            abs(landmarks - PRE_CHANGE_CROSS_LANDMARKS),
            0.10 * PRE_CHANGE_CROSS_LANDMARKS,
        )
        self.assertEqual(first["cross_tracks"], second["cross_tracks"])
        self.assertEqual(
            first["offline_poses"],
            second["offline_poses"],
            "offline pose arrays differ: "
            + ", ".join(
                differing_npz_arrays(
                    first["offline_pose_arrays"], second["offline_pose_arrays"]
                )
            ),
        )
        self.assertEqual(
            first["offline_fit"],
            second["offline_fit"],
            "offline fit arrays differ: "
            + ", ".join(
                differing_npz_arrays(
                    first["offline_fit_arrays"], second["offline_fit_arrays"]
                )
            ),
        )

    def test_alignment_snapshot_hashes_first_atlas_and_rig(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "work/run/atlas/tiles").mkdir(parents=True)
            (root / "work/run/atlas-state").mkdir(parents=True)
            (root / "calib").mkdir()
            (root / "work/run/atlas/ground.json").write_text("{}\n")
            (root / "work/run/atlas/tiles/0_0.png").write_bytes(b"tile")
            (root / "work/run/atlas-state/observations.json").write_text("[]\n")
            (root / "calib/rig.json").write_text('{"cameras":{}}\n')
            cwd = Path.cwd()
            try:
                os.chdir(root)
                hashes = snapshot_alignment_inputs()
            finally:
                os.chdir(cwd)
            self.assertTrue((root / "work/run/align-inputs/first-atlas/tiles/0_0.png").is_file())
            self.assertTrue((root / "work/run/align-inputs/rig-before.json").is_file())
            self.assertTrue((root / "work/run/align-inputs/frames.json").is_file())
            self.assertEqual(
                hashes["first_atlas"],
                hash_tree(root / "work/run/atlas"),
            )
            self.assertEqual(
                hashes["first_atlas"],
                hash_tree(root / "work/run/align-inputs/first-atlas"),
            )
            self.assertEqual(
                hashes["rig_before"],
                hash_file(root / "calib/rig.json"),
            )
            self.assertEqual(
                hashes["rig_before"],
                hash_file(root / "work/run/align-inputs/rig-before.json"),
            )


if __name__ == "__main__":
    unittest.main()
