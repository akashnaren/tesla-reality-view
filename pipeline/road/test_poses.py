"""Synthetic checks for the offline road crossfall solve. No footage.

    python -m pipeline.road.test_poses
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from pipeline.road import poses

# Main's offline solve starts road roll at 0.34 times the smoothed vehicle roll.
# This PR does not change that gain.
CROSSFALL_GAIN = 0.34


def _zyx(yaw, pitch, roll):
    return Rot.from_euler("ZYX", np.stack((yaw, -pitch, roll), -1)).as_matrix()


def _drive(n, length, yaw, roll, height=1.45):
    t = np.linspace(0.0, 40.0, n)
    s = np.linspace(0.0, length, n)
    x = np.zeros(n)
    y = np.zeros(n)
    for i in range(1, n):
        ds = s[i] - s[i - 1]
        x[i] = x[i - 1] + ds * np.cos(yaw[i - 1])
        y[i] = y[i - 1] + ds * np.sin(yaw[i - 1])
    pitch = np.zeros(n)
    z = np.full(n, height)
    T = np.zeros((n, 4, 4))
    T[:, :3, :3] = _zyx(yaw, pitch, roll)
    T[:, :3, 3] = np.stack((x, y, z), -1)
    T[:, 3, 3] = 1.0
    B = np.stack((x, y, yaw), -1)
    F = np.zeros((n, 6))
    F[:, 2] = height
    ctx = (None, None, t, B, np.zeros(n, dtype=bool))
    return ctx, F, t, T


def _offline_roll(ctx, F, t, T):
    with tempfile.TemporaryDirectory() as tmp:
        poses_dir = Path(tmp) / "poses"
        poses_dir.mkdir()
        np.savez(poses_dir / "ego_v1.npz", t=t, T_world_ego=T)
        with mock.patch.object(poses, "OUT", poses_dir):
            _T, _rp, ro, _h = poses.arena(ctx, F, live=False)
    return ro


class RoadCrossfall(unittest.TestCase):
    def test_flat_road_gives_about_zero_roll(self):
        n, length = 800, 400.0
        yaw = np.zeros(n)
        roll = np.zeros(n)
        ro = _offline_roll(*_drive(n, length, yaw, roll))
        peak = float(np.max(np.abs(np.rad2deg(ro))))
        self.assertLess(peak, 0.05, f"flat road peak roll {peak:.4f} deg")

    def test_varying_three_degree_crossfall_keeps_main_gain(self):
        # Gently curved path so the lateral system is well conditioned.
        # The 0.34 gain comes from main's solve, not from this fix.
        n, length = 2000, 2000.0
        s = np.linspace(0.0, length, n)
        yaw = 0.6 * np.sin(2.0 * np.pi * s / (length / 2.0))
        roll = np.deg2rad(3.0) * np.sin(2.0 * np.pi * s / 800.0)
        ro = _offline_roll(*_drive(n, length, yaw, roll))
        peak = float(np.max(np.abs(np.rad2deg(ro))))
        target = CROSSFALL_GAIN * 3.0
        corr = float(np.corrcoef(roll, ro)[0, 1])
        self.assertGreater(corr, 0.99, f"varying 3 deg correlation {corr:.4f}")
        self.assertLessEqual(
            abs(peak - target),
            0.10 * target,
            msg=(
                f"varying 3 deg peak {peak:.4f} deg, expected "
                f"{target:.4f} deg within 10%"
            ),
        )

    def test_nearly_straight_drive_stays_finite_and_within_five_degrees(self):
        # Ill-conditioned heading: the offline roll must stay finite and inside the clamp.
        n, length = 2000, 2000.0
        s = np.linspace(0.0, length, n)
        yaw = 1e-4 * np.sin(2.0 * np.pi * s / length)
        roll = np.deg2rad(3.0) * np.sin(2.0 * np.pi * s / 800.0)
        ro = _offline_roll(*_drive(n, length, yaw, roll))
        peak = float(np.max(np.abs(np.rad2deg(ro))))
        self.assertTrue(np.isfinite(ro).all(), "nearly straight roll is not finite")
        self.assertLessEqual(
            peak,
            5.0,
            msg=f"nearly straight peak roll {peak:.4f} deg, expected within 5 deg",
        )

    def test_large_varying_crossfall_clamps_to_five_degrees(self):
        # 30 deg peak: 0.34 times that is well above the 5 deg clamp.
        # The roll varies, so global-tilt removal cannot cancel it.
        n, length = 2000, 2000.0
        s = np.linspace(0.0, length, n)
        yaw = 0.6 * np.sin(2.0 * np.pi * s / (length / 2.0))
        roll = np.deg2rad(30.0) * np.sin(2.0 * np.pi * s / 800.0)
        ro = _offline_roll(*_drive(n, length, yaw, roll))
        peak = float(np.max(np.abs(np.rad2deg(ro))))
        self.assertGreater(peak, 4.5, f"clamp case peak {peak:.4f} deg, expected > 4.5")
        self.assertLessEqual(
            peak,
            5.0 + 1e-6,
            msg=f"clamp case peak {peak:.4f} deg, expected <= 5",
        )

    def test_constant_crossfall_on_straight_road_removed_as_global_tilt(self):
        n, length = 800, 400.0
        yaw = np.zeros(n)
        roll = np.full(n, np.deg2rad(3.0))
        ro = _offline_roll(*_drive(n, length, yaw, roll))
        peak = float(np.max(np.abs(np.rad2deg(ro))))
        self.assertLess(
            peak,
            0.05,
            f"constant 3 deg on a straight road left peak roll {peak:.4f} deg",
        )


if __name__ == "__main__":
    unittest.main()
