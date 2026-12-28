"""Unit checks for PR #9 lane consensus, repeater gates, and asphalt chroma.

Synthetic arrays only: no footage, GPU, or drive workspace.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2 as cv
import numpy as np

from pipeline.common.holdout import held
from pipeline.groundtex import chroma
from pipeline.groundtex import lane_consensus
from pipeline.groundtex import rear_align


def _strip(shift=0, dashed=False):
    rgb = np.full((64, 80, 3), 42, np.uint8)
    xs = (18 + shift, 52 + shift)
    for x in xs:
        if dashed:
            rgb[8:22, x : x + 3] = 210
            rgb[36:50, x : x + 3] = 210
        else:
            rgb[:, x : x + 3] = 210
    return rgb


class LaneConsensus(unittest.TestCase):
    def test_recovers_a_lateral_ridge_step(self):
        old = _strip(0)
        new = _strip(2)
        valid = np.ones(old.shape[:2], bool)
        dx, dy, stats = lane_consensus.overlap_shift(
            old, new, valid, origin=(0.0, 0.0), cell=0.04
        )
        self.assertTrue(stats["applied"])
        self.assertAlmostEqual(dx, -2.0, delta=0.6)
        self.assertLess(abs(dy), 0.6)
        moved = cv.warpAffine(
            new,
            np.array([[1, 0, dx], [0, 1, dy]], np.float32),
            (new.shape[1], new.shape[0]),
            flags=cv.INTER_NEAREST,
        )
        before = lane_consensus.residual_cm(old, new, valid)
        after = lane_consensus.residual_cm(old, moved, valid)
        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        self.assertLess(after, before)

    def test_rejects_an_along_track_slide_of_dashes(self):
        old = _strip(0, dashed=True)
        new = np.roll(_strip(0, dashed=True), 8, axis=0)
        valid = np.ones(old.shape[:2], bool)
        dx, dy, stats = lane_consensus.overlap_shift(
            old, new, valid, origin=(0.0, 0.0), cell=0.04
        )
        self.assertFalse(stats["applied"])
        self.assertEqual((dx, dy), (0.0, 0.0))

    def test_rejects_ridges_that_move_apart(self):
        old = _strip(0)
        new = np.full_like(old, 42)
        new[:, 16:19] = 210
        new[:, 56:59] = 210
        valid = np.ones(old.shape[:2], bool)
        _dx, _dy, stats = lane_consensus.overlap_shift(
            old, new, valid, origin=(0.0, 0.0), cell=0.04
        )
        self.assertFalse(stats["applied"])
        self.assertEqual(stats.get("reason"), "ridges disagree")

    def test_compose_translation_adds_to_the_lock(self):
        A = np.array([[1, 0, 0.5], [0, 1, -0.2]], np.float32)
        out = lane_consensus.compose_translation(A, -1.5, 0.25)
        np.testing.assert_allclose(out[:, 2], [-1.0, 0.05], atol=1e-5)


class AsphaltChroma(unittest.TestCase):
    def test_neutralize_cuts_brown_without_moving_paint(self):
        rgb = np.full((24, 24, 3), 40, np.uint8)
        rgb[:, :] = (28, 32, 58)
        rgb[10:14, :] = 220
        before = chroma.brown_fraction(rgb)
        after_im = chroma.neutralize_asphalt(rgb)
        after = chroma.brown_fraction(after_im)
        self.assertGreater(before, 0.5)
        self.assertLess(after, 0.05)
        np.testing.assert_array_equal(after_im[12], rgb[12])

    def test_bound_chroma_limits_a_red_gain(self):
        gain = np.array([0.92, 0.95, 1.12], np.float32)
        out = chroma.bound_chroma(gain)
        self.assertLessEqual(float(np.max(np.abs(out - out.mean()))), chroma.CHROMA_LIMIT + 1e-5)
        self.assertAlmostEqual(float(out.mean()), float(np.clip(gain, 0.86, 1.14).mean()), delta=0.03)

    def test_red_cast_ignores_lane_paint(self):
        rgb = np.full((8, 8, 3), (30, 34, 60), np.uint8)
        rgb[3:5, 3:5] = 230
        mask = chroma.red_cast_mask(rgb)
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[4, 4])


class RepeaterHoldoutGate(unittest.TestCase):
    def test_unused_rows_skip_holdout_and_atlas_frames(self):
        rows = [
            dict(n=1, t=2.00),
            dict(n=2, t=1.10),
            dict(n=3, t=3.40),
            dict(n=4, t=4.00),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "observations.json").write_text(
                '[{"cam": "left_repeater", "n": 4}]'
            )
            masks = Path(tmp) / "masks"
            for kind in ("road", "sky", "dyn"):
                folder = masks / kind / "left_repeater"
                folder.mkdir(parents=True)
                for n in (1, 2, 3, 4):
                    (folder / f"{n:06d}.png").write_bytes(b"")
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                with mock.patch.dict(os.environ, {"RS_HOLDOUT": "2.5:0.5:1.0"}):
                    with mock.patch(
                        "pipeline.groundtex.rear_align.frame_table", return_value=rows
                    ):
                        kept = rear_align.unused_rows(state, "left_repeater")
            finally:
                os.chdir(cwd)
        times = [row["t"] for row in kept]
        self.assertEqual(times, [2.00])
        self.assertTrue(bool(held(1.10, spec="2.5:0.5:1.0", margin=0.15)))
        self.assertTrue(bool(held(3.40, spec="2.5:0.5:1.0", margin=0.15)))
        self.assertFalse(bool(held(2.00, spec="2.5:0.5:1.0", margin=0.15)))

    def test_repeater_apply_gate_needs_unused_frame_gain(self):
        spec = rear_align.SEARCH["left_repeater"]
        baseline = dict(median_cm=20.0, p90_cm=34.0, patches=12, cost=43.8)
        weak = dict(median_cm=19.2, p90_cm=33.4, patches=12, cost=42.6)
        strong = dict(median_cm=17.4, p90_cm=31.8, patches=12, cost=39.7)
        best = dict(yaw=0.5, roll=0.0, cx=-8.0)
        self.assertFalse(rear_align._improved(best, baseline, weak, spec))
        self.assertTrue(rear_align._improved(best, baseline, strong, spec))


if __name__ == "__main__":
    unittest.main()
