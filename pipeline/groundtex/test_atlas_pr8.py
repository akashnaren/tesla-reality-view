"""Unit checks for PR #8 atlas continuity, shift gating, and night flat-field selection.

These tests use synthetic arrays only: no footage, GPU, or drive workspace.
"""

import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2 as cv
import numpy as np

from pipeline.groundtex import atlas
from pipeline.groundtex import night as night_gate


class FreshCalibrationName(unittest.TestCase):
    def test_run_does_not_shadow_the_fresh_solver(self):
        source = Path(__file__).resolve().parents[1] / "run" / "calibration.py"
        tree = ast.parse(source.read_text())
        names = {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("solve_fresh", names)
        self.assertNotIn("fresh", names)
        run = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run"
        )
        assigned = {
            target.id
            for node in ast.walk(run)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        self.assertNotIn("fresh", assigned)
        called = {
            node.func.id
            for node in ast.walk(run)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("solve_fresh", called)
        self.assertIn("fresh_bundle", called)
        self.assertIn("keep_fresh_bundle", called)

    def test_drive_hashes_missing_masks_without_aborting(self):
        source = Path(__file__).resolve().parents[1] / "run" / "drive.py"
        text = source.read_text()
        self.assertIn('{"missing": True}', text)
        self.assertIn("calib/masks", text)
        self.assertIn("rig_path.is_file()", text)


class NightFlatfieldGate(unittest.TestCase):
    def test_explicit_zero_disables_even_at_night(self):
        with mock.patch.dict(os.environ, {"GT_FLATFIELD": "0"}, clear=False):
            self.assertFalse(night_gate.flatfield_enabled(night=True))

    def test_explicit_one_enables_even_in_daylight(self):
        with mock.patch.dict(os.environ, {"GT_FLATFIELD": "1"}, clear=False):
            self.assertTrue(night_gate.flatfield_enabled(night=False))

    def test_auto_enables_only_for_night(self):
        env = {k: v for k, v in os.environ.items() if k != "GT_FLATFIELD"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(night_gate.flatfield_enabled(night=True))
            self.assertFalse(night_gate.flatfield_enabled(night=False))

    def test_recording_is_night_from_dark_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "front"
            folder.mkdir()
            dark = np.full((32, 32), 28, np.uint8)
            bright = np.full((32, 32), 160, np.uint8)
            cv.imwrite(str(folder / "000001.jpg"), dark)
            cv.imwrite(str(folder / "000002.jpg"), dark)
            self.assertTrue(night_gate.recording_is_night(tmp, cam="front"))
            cv.imwrite(str(folder / "000001.jpg"), bright)
            cv.imwrite(str(folder / "000002.jpg"), bright)
            self.assertFalse(night_gate.recording_is_night(tmp, cam="front"))


class FallbackShiftGate(unittest.TestCase):
    def test_rejects_near_cap_same_camera_shift(self):
        A = np.array([[1, 0, 8.5], [0, 1, 3.0]], np.float32)  # ~36 cm at 4 cm/px
        stats = dict(matches=12, after_cm=1.2, fallback="same-camera")
        self.assertFalse(atlas.accept_fallback(A, stats, box_wh=(80, 60)))

    def test_accepts_small_consistent_shift(self):
        A = np.array([[1, 0, 1.2], [0, 1, -0.4]], np.float32)
        stats = dict(matches=18, after_cm=1.1, fallback="same-camera")
        self.assertTrue(atlas.accept_fallback(A, stats, box_wh=(80, 60)))

    def test_rejects_shift_that_disagrees_with_front_paint(self):
        A = np.array([[1, 0, 2.4], [0, 1, 0.0]], np.float32)
        stats = dict(matches=14, after_cm=1.4, fallback="same-camera")
        front = np.zeros((40, 40), np.uint8)
        front[18:22, 8:16] = 220
        moved = np.zeros_like(front)
        moved[18:22, 28:36] = 220
        self.assertFalse(
            atlas.accept_fallback(
                A,
                stats,
                box_wh=(40, 40),
                front_rgb=front,
                warped_rgb=moved,
                front_mask=np.ones((40, 40), bool),
            )
        )

    def test_accepts_small_shift_when_bright_centroids_disagree(self):
        A = np.array([[1, 0, 0.3], [0, 1, -0.1]], np.float32)
        stats = dict(matches=14, after_cm=0.4, fallback="same-camera")
        front = np.zeros((40, 40), np.uint8)
        front[4:8, 4:8] = 220
        moved = np.zeros_like(front)
        moved[30:36, 30:36] = 220
        self.assertTrue(
            atlas.accept_fallback(
                A,
                stats,
                box_wh=(40, 40),
                front_rgb=front,
                warped_rgb=moved,
                front_mask=np.ones((40, 40), bool),
            )
        )


class PaintAndFeather(unittest.TestCase):
    def test_paint_component_keeps_one_owner(self):
        ids = np.ones((24, 24), np.int32)
        ids[:, 12:] = 2
        rgb = np.full((24, 24, 3), 40, np.uint8)
        rgb[10:14, :] = 210
        q = np.ones((24, 24), np.float32)
        q[:, 12:] = 1.4
        locked = atlas.lock_paint_owners(ids, rgb, q)
        paint = locked[10:14, 2:22]
        self.assertEqual(len(np.unique(paint)), 1)
        # Asphalt beside the marking keeps the seam owner.
        self.assertEqual(int(locked[8, 4]), 1)
        self.assertEqual(int(locked[8, 20]), 2)

    def test_painted_cell_stays_with_the_camera_that_shows_paint(self):
        ids = np.full((6, 6), 2, np.int32)
        prev_id = np.ones((6, 6), np.int32)
        prev_rgb = np.full((6, 6, 3), 40, np.uint8)
        prev_rgb[2:4, :] = 210
        new_rgb = np.full((6, 6, 3), 40, np.uint8)
        kept = atlas.keep_painted_cells(ids, prev_id, prev_rgb, 2, new_rgb)
        self.assertTrue(np.all(kept[2:4, :] == 1))
        self.assertTrue(np.all(kept[0, :] == 2))
        shifted = np.full((6, 6, 3), 40, np.uint8)
        shifted[4:6, :] = 210
        ghost_ids = np.full((6, 6), 2, np.int32)
        kept = atlas.keep_painted_cells(ghost_ids, prev_id, prev_rgb, 2, shifted)
        self.assertTrue(np.all(kept[4:6, :] == 1))

    def test_paint_lock_does_not_take_uncovered_cells(self):
        current = np.ones((8, 8), np.int32)
        locked = np.full((8, 8), 2, np.int32)
        prev = np.ones((8, 8), np.int32)
        q = np.ones((8, 8), np.float32)
        q[:, 4:] = 0
        covered = atlas.cover_paint_lock(locked, current, prev, 2, q)
        self.assertTrue(np.all(covered[:, :4] == 2))
        self.assertTrue(np.all(covered[:, 4:] == 1))

    def test_feather_reduces_strip_step_without_moving_paint(self):
        rgb = np.full((32, 48, 3), 50, np.uint8)
        rgb[:, 24:] = 90
        rgb[14:18, :] = 220
        labels = np.ones((32, 48), np.int32)
        labels[:, 24:] = 2
        other = rgb.copy()
        other[:, 24:] = 52
        other[14:18, :] = 220
        blended = atlas.feather_strip(rgb, labels, other, radius=6)
        step_before = abs(int(rgb[8, 23, 0]) - int(rgb[8, 24, 0]))
        step_after = abs(int(blended[8, 23, 0]) - int(blended[8, 24, 0]))
        self.assertLess(step_after, step_before)
        np.testing.assert_array_equal(blended[15, 20], rgb[15, 20])

    def test_along_track_gain_is_smooth_and_bounded(self):
        lum = np.array([40, 42, 70, 41, 39, 68, 40], np.float32)
        gain = atlas.along_track_gain(lum, smooth=2.0)
        self.assertEqual(gain.shape, lum.shape)
        self.assertTrue(np.all(gain >= 0.90) and np.all(gain <= 1.10))
        self.assertLess(float(np.max(np.abs(np.diff(gain)))), 0.08)


if __name__ == "__main__":
    unittest.main()
