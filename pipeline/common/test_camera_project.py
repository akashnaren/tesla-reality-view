"""Camera.project must return the same bits for the same camera-frame points.

    python -m pipeline.common.test_camera_project
"""

import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from pipeline.common.rig import Camera

SIZE = (640, 480)
REPEATS = 400


def fisheye(folder):
    folder = Path(folder)
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(folder / "masks/front.png"), np.full(SIZE[::-1], 255, np.uint8))
    spec = dict(
        width=SIZE[0],
        height=SIZE[1],
        model="OPENCV_FISHEYE",
        params=[420, 420, 320, 240, 0, 0, 0, 0],
        T_ego_cam=np.eye(4).tolist(),
        time_offset_s=0.0,
        rs_readout_s=0.0,
        mask="masks/front.png",
    )
    return Camera("front", spec, folder)


def plane_points():
    rng = np.random.default_rng(1008)
    n = 2028
    xy = rng.uniform([-15, -20], [15, 8], (n, 2))
    z = rng.uniform(1.0, 25.0, n)
    return np.column_stack([xy, z])


def spread_points():
    rng = np.random.default_rng(1)
    n = 2028
    return np.column_stack(
        [rng.normal(0, 6, n), rng.normal(-4, 8, n), rng.uniform(0.5, 40, n)]
    )


class CameraProjectStability(unittest.TestCase):
    def test_fisheye_project_repeats_bit_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            cam = fisheye(tmp)
            points = plane_points()
            base_uv, base_geom = cam.project(points)
            base_uv = np.array(base_uv, copy=True)
            base_geom = np.array(base_geom, copy=True)
            for i in range(REPEATS):
                uv, geom = cam.project(points)
                self.assertTrue(
                    np.array_equal(uv, base_uv),
                    f"same-array uv changed on call {i}",
                )
                self.assertTrue(
                    np.array_equal(geom, base_geom),
                    f"same-array visibility changed on call {i}",
                )

            points = spread_points()
            base_uv = np.array(cam.project(points)[0], copy=True)
            for i in range(REPEATS):
                uv = cam.project(points.copy())[0]
                self.assertTrue(
                    np.array_equal(uv, base_uv),
                    f"fresh-copy uv changed on call {i}",
                )

    def test_single_point_keeps_vector_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            cam = fisheye(tmp)
            uv, geom = cam.project(np.array([0.2, -0.1, 4.0]))
            self.assertEqual(uv.shape, (2,))
            self.assertEqual(np.shape(geom), ())


if __name__ == "__main__":
    unittest.main()
