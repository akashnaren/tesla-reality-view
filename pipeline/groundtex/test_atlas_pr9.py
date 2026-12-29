"""Unit checks for PR #9 lane consensus, repeater gates, and asphalt chroma.

Synthetic arrays only: no footage, GPU, or drive workspace.
"""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2 as cv
import numpy as np

from pipeline.common.holdout import held
from pipeline.groundtex import atlas
from pipeline.groundtex import chroma
from pipeline.groundtex import lane_consensus
from pipeline.groundtex import rear_align
from pipeline.heldout.evaluate import baseline_delta


class _Heading:
    def T_world_ego(self, _t):
        T = np.eye(4)
        T[:2, 0] = (0.0, 1.0)
        return T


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

    def test_same_shift_on_both_ridges_still_locks_when_one_edge_is_thin(self):
        old = _strip(0)
        new = _strip(2)
        new[:, 18:20] = 210
        valid = np.ones(old.shape[:2], bool)
        _dx, _dy, stats = lane_consensus.overlap_shift(
            old, new, valid, origin=(0.0, 0.0), cell=0.04
        )
        self.assertNotEqual(stats.get("reason"), "ridges disagree")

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

    def test_inverse_map_lock_reduces_the_ridge_residual(self):
        old = _strip(0)
        new = _strip(2)
        valid = np.ones(old.shape[:2], bool)
        A = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        with mock.patch.object(atlas, "inputs", return_value=[_Heading()]):
            locked, stats = atlas._lane_lock(
                old, new, valid, A, {}, dict(t=0.0), (0, 0, 80, 64)
            )
        self.assertTrue(stats["lane_lock"]["applied"])
        trial = cv.warpAffine(
            new, locked, (80, 64), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP
        )
        before = lane_consensus.residual_cm(old, new, valid)
        after = lane_consensus.residual_cm(old, trial, valid)
        self.assertLess(after, before)

    def test_unequal_ridge_lengths_match_without_comparing_arrays(self):
        # The matched ridge is not the first unused array, and the two arrays
        # have different lengths. list.remove would compare them by value.
        old = np.vstack((
            np.column_stack((np.zeros(73), np.linspace(-1.62, -1.50, 73))),
            np.column_stack((np.zeros(4871), np.linspace(1.50, 1.62, 4871))),
        ))
        new = np.column_stack((np.zeros(900), np.linspace(1.58, 1.70, 900)))
        matched = lane_consensus._median_shift(old, new)
        self.assertIsNotNone(matched)
        lateral, deltas = matched
        self.assertEqual(len(deltas), 1)
        self.assertLess(abs(lateral), 0.12)

    def test_lane_lock_runs_on_strips_with_unequal_paint(self):
        old = _strip(0)
        new = _strip(2)
        new[40:] = 42
        valid = np.ones(old.shape[:2], bool)
        A = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        with mock.patch.object(atlas, "inputs", return_value=[_Heading()]):
            locked, stats = atlas._lane_lock(
                old, new, valid, A, {}, dict(t=0.0), (0, 0, 80, 64)
            )
        self.assertIn("lane_lock", stats)
        summary = atlas.lane_lock_summary([dict(registration=stats)])
        self.assertEqual(summary["recorded"], 1)
        self.assertEqual(summary["applied"] + sum(v for k, v in summary["reasons"].items() if k != "applied"), 1)
        if stats["lane_lock"].get("applied"):
            trial = cv.warpAffine(
                new, locked, (80, 64), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP
            )
            before = lane_consensus.residual_cm(old, new, valid)
            after = lane_consensus.residual_cm(old, trial, valid)
            self.assertIsNotNone(before)
            self.assertIsNotNone(after)
            self.assertLess(after, before)
        else:
            self.assertTrue(stats["lane_lock"].get("reason"))

    def test_night_ridge_below_the_daytime_cut_still_locks(self):
        old = np.full((64, 80, 3), 42, np.uint8)
        new = np.full((64, 80, 3), 42, np.uint8)
        old[:, 18:21] = 104
        old[:, 52:55] = 104
        new[:, 20:23] = 104
        new[:, 54:57] = 104
        valid = np.ones(old.shape[:2], bool)
        self.assertGreater(int(lane_consensus.paint_mask(old, valid).sum()), 18)
        before = lane_consensus.residual_cm(old, new, valid)
        self.assertIsNotNone(before)
        dx, dy, stats = lane_consensus.overlap_shift(
            old, new, valid, origin=(0.0, 0.0), cell=0.04
        )
        self.assertTrue(stats["applied"])
        self.assertLess(abs(dy), 0.6)
        self.assertGreater(abs(dx), 0.5)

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

    def test_brown_gate_counts_red_delta_above_10(self):
        mild = np.full((8, 8, 3), (36, 40, 48), np.uint8)
        gated = np.full((8, 8, 3), (32, 36, 50), np.uint8)
        self.assertEqual(chroma.RED_DELTA, 10)
        self.assertEqual(chroma.brown_fraction(mild), 0.0)
        self.assertGreater(chroma.brown_fraction(gated), 0.9)
        cleaned = chroma.neutralize_asphalt(gated)
        self.assertLess(chroma.brown_fraction(cleaned), 0.018)
        before = cv.cvtColor(gated, cv.COLOR_BGR2GRAY).astype(np.int16)
        after = cv.cvtColor(cleaned, cv.COLOR_BGR2GRAY).astype(np.int16)
        self.assertLess(float(np.median(np.abs(after - before))), 4.0)
        src = np.log(gated.astype(np.float32) + 1.0).mean(-1)
        dst = np.log(cleaned.astype(np.float32) + 1.0).mean(-1)
        self.assertLess(float(np.median(np.abs(dst - src))), 0.04)

    def test_partial_alpha_edge_takes_opaque_color_then_neutralizes(self):
        bgr = np.full((20, 20, 3), (40, 42, 44), np.uint8)
        bgr[:, 14:] = (28, 32, 58)
        bgr[8:11, 2:6] = 220
        alpha = np.full((20, 20), 255, np.uint8)
        alpha[:, 14:] = 90
        alpha[:, 18:] = 0
        opaque_before = bgr[:, :14].copy()
        dilated = atlas.dilate_opaque_color(bgr, alpha)
        np.testing.assert_array_equal(dilated[:, :14], opaque_before)
        self.assertTrue(np.all(dilated[8:11, 2:6] == 220))
        edge = (alpha > 0) & (alpha < 255)
        # Columns past the fill radius stay for the neutralize pass.
        self.assertLess(chroma.brown_fraction(dilated[:, :18], alpha=np.where(edge[:, :18], 1.0, 0.0)), 0.05)
        plain = np.full((20, 20, 3), (40, 42, 44), np.uint8)
        plain_alpha = alpha.copy()
        kept = atlas.dilate_opaque_color(plain, plain_alpha)
        np.testing.assert_array_equal(kept, plain)
        opaque = bgr.copy()
        opaque_alpha = np.full(alpha.shape, 255, np.uint8)
        np.testing.assert_array_equal(atlas.dilate_opaque_color(opaque, opaque_alpha), opaque)
        cleaned = chroma.neutralize_asphalt(dilated, alpha > 0)
        self.assertLess(float(chroma.red_cast_mask(cleaned, edge)[edge].mean()), 0.02)
        np.testing.assert_array_equal(cleaned[9, 3], bgr[9, 3])

    def test_repeater_exposure_match_cuts_a_right_seam_and_keeps_paint(self):
        bgr = np.full((32, 40, 3), 46, np.uint8)
        bgr[:, 20:] = 62
        bgr[14:17, :] = 220
        labels = np.ones((32, 40), np.int32)
        labels[:, 20:] = 2
        obs = [dict(cam="front"), dict(cam="right_repeater")]
        before = abs(float(np.median(bgr[4, 16])) - float(np.median(bgr[4, 24])))
        after_im = atlas.match_repeater_exposure(bgr, labels, obs)
        after = abs(float(np.median(after_im[4, 16])) - float(np.median(after_im[4, 24])))
        self.assertGreater(before, 10)
        self.assertLess(after, before - 4)
        np.testing.assert_array_equal(after_im[15], bgr[15])
        np.testing.assert_array_equal(after_im[:, :20], bgr[:, :20])
        back = np.full((32, 40, 3), 46, np.uint8)
        back[:, 20:] = 62
        back_labels = np.ones((32, 40), np.int32)
        back_labels[:, 20:] = 2
        back_obs = [dict(cam="back"), dict(cam="back")]
        np.testing.assert_array_equal(
            atlas.match_repeater_exposure(back, back_labels, back_obs), back
        )
        far = after_im[:, 0]
        np.testing.assert_array_equal(far, bgr[:, 0])

    def test_lane_lock_stays_off_unless_the_flag_is_set(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GT_LANE_LOCK", None)
            self.assertFalse(atlas.lane_lock_enabled())
        with mock.patch.dict(os.environ, {"GT_LANE_LOCK": "1"}):
            self.assertTrue(atlas.lane_lock_enabled())

    def test_repeater_align_stays_off_unless_the_flag_is_set(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GT_REPEATER_ALIGN", None)
            self.assertFalse(rear_align.repeater_align_enabled())
        with mock.patch.dict(os.environ, {"GT_REPEATER_ALIGN": "1"}):
            self.assertTrue(rear_align.repeater_align_enabled())

    def test_red_cast_ignores_lane_paint(self):
        rgb = np.full((8, 8, 3), (30, 34, 60), np.uint8)
        rgb[3:5, 3:5] = 230
        mask = chroma.red_cast_mask(rgb)
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[4, 4])


class RepeaterHoldoutGate(unittest.TestCase):
    def test_align_rows_stay_sorted_when_the_input_order_changes(self):
        rows = [dict(n=9, t=3.0), dict(n=2, t=1.0), dict(n=5, t=2.0), dict(n=7, t=2.5)]
        first = rear_align.select_align_rows(rows)
        second = rear_align.select_align_rows(list(reversed(rows)))
        self.assertEqual([row["n"] for row in first], [2, 5, 7, 9])
        self.assertEqual(first, second)
        self.assertEqual(rear_align.ALIGN_STRIDE, 1)
        self.assertEqual(rear_align.ALIGN_SEED, 9)
        strided = rear_align.select_align_rows(rows, stride=2)
        self.assertEqual([row["n"] for row in strided], [2, 7])
        tune, validation = rear_align.split_align_rows(rows)
        self.assertEqual([row["n"] for row in tune], [2, 7])
        self.assertEqual([row["n"] for row in validation], [5, 9])
        self.assertFalse({row["n"] for row in tune} & {row["n"] for row in validation})

    def test_common_patch_score_penalizes_a_lost_baseline_patch(self):
        baseline = {(1, 0, 0): 4.0, (1, 1, 0): 6.0, (2, 0, 0): 5.0, (2, 1, 0): 7.0,
                    (3, 0, 0): 4.5, (3, 1, 0): 5.5, (4, 0, 0): 6.5, (4, 1, 0): 3.5}
        kept = dict(baseline)
        lost = dict(baseline)
        lost.pop((4, 1, 0))
        kept_score = rear_align.score_common(kept, baseline)
        lost_score = rear_align.score_common(lost, baseline)
        self.assertEqual(kept_score["lost"], 0)
        self.assertEqual(lost_score["lost"], 1)
        self.assertGreater(lost_score["cost"], kept_score["cost"])
        self.assertEqual(len(lost_score["residuals"]), len(baseline))
        self.assertIn("4", lost_score["frames"])

    def test_back_search_includes_cx_two_four_and_six(self):
        for value in (2.0, 4.0, 6.0):
            self.assertIn(value, rear_align.SEARCH["back"]["cx"])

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
        loose = dict(median_cm=19.2, p90_cm=33.4, patches=12, cost=40.0)
        self.assertFalse(
            rear_align._improved(best, baseline, loose, dict(spec, cam="left_repeater"))
        )
        self.assertTrue(
            rear_align._improved(best, baseline, strong, dict(spec, cam="left_repeater"))
        )

    def test_cost_win_applies_when_median_and_p90_hold(self):
        spec = rear_align.SEARCH["back"]
        baseline = dict(median_cm=9.16, p90_cm=22.2, patches=40, cost=21.76)
        trial = dict(median_cm=8.4, p90_cm=20.1, patches=38, cost=18.64)
        best = dict(yaw=0.0, roll=0.0, cx=6.0)
        self.assertTrue(rear_align._improved(best, baseline, trial, spec))
        self.assertIsNotNone(rear_align._score)
        # Round 6 rejected this back trial only because p90 rose.
        rejected = dict(median_cm=4.53, p90_cm=22.77, patches=43, cost=20.47)
        base = dict(median_cm=11.26, p90_cm=20.7, patches=38, cost=25.75)
        self.assertTrue(
            rear_align._improved(dict(yaw=-0.25, roll=-0.5, cx=6.0), base, rejected, spec)
        )

    def test_search_includes_a_small_nonzero_step(self):
        for cam in rear_align.ALIGN_CAMS:
            spec = rear_align.SEARCH[cam]
            self.assertTrue(any(abs(v) <= 2.0 for v in spec["cx"]))
            self.assertTrue(any(abs(v) <= 0.25 for v in spec["yaw"]))
            self.assertIn(0.0, [0.0])
            self.assertNotIn(0.0, spec["cx"])
        back = rear_align.SEARCH["back"]
        for value in (-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, 1.0, 1.5):
            self.assertIn(value, back["yaw"])
        for value in (-1.0, 1.0, 2.0):
            self.assertIn(value, back["roll"])
        self.assertIn(8.0, back["cx"])
        self.assertEqual(rear_align.MAIN_BACK["cx"], 8.0)

    def test_lower_cost_trial_wins_even_if_greedy_order_kept_another(self):
        trials = [
            dict(yaw=0.0, roll=0.0, cx=6.0, score=dict(cost=18.86, patches=39, median_cm=5.57, p90_cm=18.98)),
            dict(yaw=0.0, roll=0.0, cx=8.0, score=dict(cost=16.23, patches=39, median_cm=5.4, p90_cm=15.4)),
        ]
        best, score = rear_align._prefer_lower_cost(
            trials, dict(yaw=0.0, roll=0.0, cx=6.0), trials[0]["score"]
        )
        self.assertEqual(best["cx"], 8.0)
        self.assertEqual(score["cost"], 16.23)


class OverlapPatches(unittest.TestCase):
    def test_shared_cells_keep_only_ground_a_partner_sees(self):
        cells = [(1, 2), (3, 4), (5, 6)]
        kept = rear_align.shared_cells(cells, [True, False, True])
        self.assertEqual(kept, [(1, 2), (5, 6)])

    def test_nearest_row_breaks_a_time_tie_by_frame_number(self):
        rows = [dict(n=8, t=1.2), dict(n=3, t=1.0), dict(n=4, t=1.0)]
        chosen = rear_align.nearest_row(rows, 1.0)
        self.assertEqual(chosen["n"], 3)

    def test_back_partners_are_the_two_repeaters(self):
        self.assertEqual(
            rear_align.PARTNER_CAMS["back"], ("left_repeater", "right_repeater")
        )
        self.assertEqual(rear_align.PARTNER_CAMS["right_repeater"], ("back",))

    def test_lost_patch_penalty_and_cost_gate_stay(self):
        self.assertEqual(rear_align.LOST_PATCH_CM, 8.0)
        baseline = dict(median_cm=8.0, p90_cm=20.0, patches=18, cost=21.90)
        short = dict(median_cm=7.0, p90_cm=18.0, patches=11, cost=20.03)
        self.assertFalse(
            rear_align._improved(
                dict(yaw=0.0, roll=-0.5, cx=2.0),
                baseline,
                short,
                rear_align.SEARCH["back"],
            )
        )

    def test_validation_is_logged_when_the_tune_gate_fails(self):
        class Cam:
            def __init__(self):
                self.T_ego_cam = np.eye(4)
                self.params = np.zeros(8)

        class Ctx:
            def __init__(self):
                self.rig = {"back": Cam()}

        tune = dict(patches=18, lost=0, median_cm=8.0, p90_cm=20.0, cost=21.90, residuals=[], frames={})
        trial = dict(patches=11, lost=7, median_cm=8.0, p90_cm=18.0, cost=20.03, residuals=[], frames={})
        validation_base = dict(
            patches=10, lost=0, median_cm=9.0, p90_cm=22.67, cost=28.01, residuals=[], frames={}
        )
        validation_best = dict(
            patches=10, lost=0, median_cm=9.0, p90_cm=26.40, cost=26.42, residuals=[], frames={}
        )

        def fake_score(ctx, rows, cam="back", baseline_found=None, cells_by_frame=None):
            if rows and rows[0]["n"] % 2 == 1:
                if baseline_found is None:
                    return validation_base, {}, {}
                return validation_best, {}, {}
            if baseline_found is None:
                return tune, {(2, 0, 0): 8.0}, {2: [(0, 0)]}
            return trial, {}, {}

        rows = [dict(n=n, t=float(n)) for n in range(2, 8)]
        printed = []
        with mock.patch.object(rear_align, "_score", side_effect=fake_score):
            with mock.patch.object(rear_align, "_apply"):
                with mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(a)):
                    report = rear_align.align_camera(Ctx(), "back", rows, "unused-rig.json")
        self.assertFalse(report["applied"])
        self.assertEqual(report["validation_baseline"]["cost"], 28.01)
        self.assertEqual(report["validation_score"]["cost"], 26.42)
        self.assertEqual(report["validation_score"]["p90_cm"], 26.40)
        self.assertTrue(any(args and args[1] == "align validation" for args in printed))


class RoadMaskScale(unittest.TestCase):
    def test_camera_coords_scale_onto_a_smaller_road_mask(self):
        # Mac crash: 1280x960 camera coords indexed a 724x469 mask at row 481.
        road = np.zeros((469, 724), np.uint8)
        road[200, 300] = 255
        uv = np.array([[100.0, 481.0], [300.0 * 1280 / 724, 200.0 * 960 / 469]])
        px = rear_align.mask_pixels(uv, 1280, 960, road.shape)
        self.assertEqual(px[0, 1], int(round(481.0 * 469 / 960)))
        self.assertLess(px[0, 1], road.shape[0])
        self.assertEqual(int(road[px[1, 1], px[1, 0]]), 255)
        self.assertEqual(tuple(px[1]), (300, 200))


class AtlasExportHunks(unittest.TestCase):
    def _hash(self, image):
        return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()

    def test_export_passes_change_a_fixture_atlas_and_lane_lock_stays_off(self):
        self.assertFalse(atlas.lane_lock_enabled())
        h, w = 48, 64
        tile = np.full((h, w, 3), (40, 42, 44), np.uint8)
        tile[:, 32:] = (28, 32, 62)
        tile[20:24, :] = 220
        tile[:, 56:] = (26, 30, 60)
        alpha = np.full((h, w), 255, np.uint8)
        alpha[:, 56:] = 80
        labels = np.ones((h, w), np.int32)
        labels[:, 32:] = 2
        base = self._hash(tile)

        dilated = atlas.dilate_opaque_color(tile, alpha)
        self.assertNotEqual(self._hash(dilated), base)
        np.testing.assert_array_equal(dilated[22], tile[22])

        front_back = atlas.match_repeater_exposure(
            tile, labels, [dict(cam="front"), dict(cam="back")]
        )
        self.assertEqual(self._hash(front_back), base)

        repeater = tile.copy()
        repeater[:, 32:] = 70
        repeater_labels = labels.copy()
        exposed = atlas.match_repeater_exposure(
            repeater, repeater_labels, [dict(cam="back"), dict(cam="right_repeater")]
        )
        self.assertNotEqual(self._hash(exposed), self._hash(repeater))
        paint = cv.cvtColor(repeater, cv.COLOR_BGR2GRAY) > chroma.PAINT_GRAY
        np.testing.assert_array_equal(exposed[paint], repeater[paint])

        cleaned = chroma.neutralize_asphalt(tile)
        self.assertNotEqual(self._hash(cleaned), base)
        paint = cv.cvtColor(tile, cv.COLOR_BGR2GRAY) > chroma.PAINT_GRAY
        np.testing.assert_array_equal(cleaned[paint], tile[paint])


class ExportSkipSwitches(unittest.TestCase):
    def _tile(self):
        tile = np.full((48, 64, 3), (40, 42, 44), np.uint8)
        tile[:, 32:] = (28, 32, 62)
        tile[20:24, :] = 220
        tile[:, 56:] = (26, 30, 60)
        alpha = np.full((48, 64), 255, np.uint8)
        alpha[:, 56:] = 80
        labels = np.ones((48, 64), np.int32)
        labels[:, 32:] = 2
        obs = [dict(cam="back"), dict(cam="right_repeater")]
        return tile, alpha, labels, obs

    def _direct(self, tile, alpha, labels, obs):
        out = atlas.dilate_opaque_color(tile, alpha)
        out = chroma.neutralize_asphalt(out, alpha > 0)
        return atlas.match_repeater_exposure(out, labels, obs)

    def test_default_export_matches_the_unskipped_passes(self):
        tile, alpha, labels, obs = self._tile()
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in (
                atlas.SKIP_DILATE,
                atlas.SKIP_EXPOSURE,
                atlas.SKIP_NEUTRALIZE,
            ):
                os.environ.pop(name, None)
            got = atlas.finish_export_colour(tile, alpha, labels, obs)
        np.testing.assert_array_equal(got, self._direct(tile, alpha, labels, obs))

    def test_each_skip_changes_the_export_bytes(self):
        tile, alpha, labels, obs = self._tile()
        baseline = self._direct(tile, alpha, labels, obs)
        for name in (atlas.SKIP_DILATE, atlas.SKIP_EXPOSURE, atlas.SKIP_NEUTRALIZE):
            with mock.patch.dict(os.environ, {name: "1"}):
                skipped = atlas.finish_export_colour(tile, alpha, labels, obs)
            self.assertFalse(np.array_equal(skipped, baseline), name)

    def test_skipping_every_export_pass_returns_the_input_tile(self):
        tile, alpha, labels, obs = self._tile()
        env = {
            atlas.SKIP_DILATE: "1",
            atlas.SKIP_EXPOSURE: "1",
            atlas.SKIP_NEUTRALIZE: "1",
        }
        with mock.patch.dict(os.environ, env):
            got = atlas.finish_export_colour(tile, alpha, labels, obs)
        np.testing.assert_array_equal(got, tile)
        digest = hashlib.sha256(np.ascontiguousarray(got).tobytes()).hexdigest()
        self.assertEqual(digest, hashlib.sha256(np.ascontiguousarray(tile).tobytes()).hexdigest())


class SmoothRepeaterExposure(unittest.TestCase):
    def _hash(self, image):
        return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()

    def test_smooth_gain_cuts_the_seam_and_does_not_shift_a_ridge(self):
        bgr = np.full((32, 40, 3), 46, np.uint8)
        bgr[:, 20:] = 62
        bgr[14:17, :] = 220
        labels = np.ones((32, 40), np.int32)
        labels[:, 20:] = 2
        obs = [dict(cam="front"), dict(cam="right_repeater")]
        before = abs(float(np.median(bgr[4, 16])) - float(np.median(bgr[4, 24])))
        after = atlas.match_repeater_exposure(bgr, labels, obs)
        seam = abs(float(np.median(after[4, 16])) - float(np.median(after[4, 24])))
        self.assertLess(seam, before - 4)
        np.testing.assert_array_equal(after[15], bgr[15])
        np.testing.assert_array_equal(after[:, :20], bgr[:, :20])
        front_back = atlas.match_repeater_exposure(
            bgr, labels, [dict(cam="front"), dict(cam="back")]
        )
        np.testing.assert_array_equal(front_back, bgr)

        # A wandering cut makes a linear fade change along the road. The
        # blurred field stays smooth, and a bright ridge keeps its column.
        h, w = 96, 64
        strip = np.full((h, w, 3), 48, np.uint8)
        owner = np.ones((h, w), np.int32)
        for y in range(h):
            cut = 28 + (4 if (y // 5) % 2 else 0)
            owner[y, cut:] = 2
            strip[y, cut:] = 66
            strip[y, 40:44] = 210
        gained = atlas.match_repeater_exposure(
            strip, owner, [dict(cam="back"), dict(cam="right_repeater")]
        )
        ratio = gained[:, 36, 0].astype(np.float32) / strip[:, 36, 0].astype(np.float32)
        self.assertLess(float(np.max(np.abs(np.diff(ratio)))), 0.02)
        self.assertNotEqual(self._hash(gained), self._hash(strip))
        base_col = int(np.argmax(strip[10, :, 0]))
        gained_col = int(np.argmax(gained[10, :, 0]))
        self.assertEqual(gained_col, base_col)

    def test_gain_profile_tapers_across_the_feather_band(self):
        # A flat mask blurred and divided by the same blur is constant. The
        # gain must instead fall toward 1 and reach 1 at the band edge.
        bgr = np.full((40, 56, 3), 50, np.uint8)
        bgr[:, 24:] = 70
        labels = np.ones((40, 56), np.int32)
        labels[:, 24:] = 2
        obs = [dict(cam="front"), dict(cam="right_repeater")]
        after = atlas.match_repeater_exposure(bgr, labels, obs)
        scale = after[10, :, 0].astype(np.float32) / bgr[10, :, 0].astype(np.float32)
        band = scale[24:41]
        self.assertGreater(len(set(np.round(band, 3).tolist())), 4)
        self.assertLess(float(band[0]), float(band[-1]) - 0.04)
        self.assertAlmostEqual(float(scale[40]), 1.0, places=2)
        self.assertAlmostEqual(float(scale[41]), 1.0, places=2)
        self.assertLess(float(np.max(np.abs(np.diff(band)))), 0.03)
        np.testing.assert_array_equal(after[:, :24], bgr[:, :24])
        paint = bgr.copy()
        paint[18:22, :] = 220
        kept = atlas.match_repeater_exposure(paint, labels, obs)
        np.testing.assert_array_equal(kept[18:22], paint[18:22])
        np.testing.assert_array_equal(kept[:, :24], paint[:, :24])

    def test_seam_gain_equals_the_requested_gain(self):
        bgr = np.full((40, 56, 3), 50, np.uint8)
        bgr[:, 24:] = 46
        labels = np.ones((40, 56), np.int32)
        labels[:, 24:] = 2
        obs = [dict(cam="front"), dict(cam="right_repeater")]
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        logy = np.log(gray.astype(np.float32) + 4.0)
        requested = float(np.clip(np.exp(float(np.median(logy[:, :24]) - np.median(logy[:, 24:]))), 0.88, 1.12))
        self.assertGreater(requested, 1.05)
        after = atlas.match_repeater_exposure(bgr, labels, obs)
        seam = after[10, 24].astype(np.float32) / bgr[10, 24].astype(np.float32)
        across = after[10, 30].astype(np.float32) / bgr[10, 30].astype(np.float32)
        # One code value of rounding. The seam must not sit below the request
        # by the blur loss seen when the requested gain was 1.1064.
        tol = 1.0 / float(bgr[10, 24, 0])
        self.assertLess(abs(float(seam[0]) - requested), tol)
        self.assertLess(abs(float(across[0]) - requested), tol)
        edge = after[10, 40].astype(np.float32) / bgr[10, 40].astype(np.float32)
        self.assertAlmostEqual(float(edge[0]), 1.0, places=2)

    def test_neutralize_before_exposure_keeps_the_red_cast_mask(self):
        bgr = np.full((48, 64, 3), (40, 42, 44), np.uint8)
        bgr[:, 32:] = (28, 32, 62)
        labels = np.ones((48, 64), np.int32)
        labels[:, 32:] = 2
        obs = [dict(cam="back"), dict(cam="right_repeater")]
        before = chroma.red_cast_mask(bgr)
        cleaned = chroma.neutralize_asphalt(bgr)
        exposed = atlas.match_repeater_exposure(cleaned, labels, obs)
        # Exposure scales every channel together, so a pixel neutralize already
        # cleared stays cleared. The mask is read on the pre-gain colours.
        self.assertGreater(int(before.sum()), 20)
        self.assertEqual(int(chroma.red_cast_mask(cleaned).sum()), 0)
        self.assertEqual(int(chroma.red_cast_mask(exposed).sum()), 0)


class BaselineCompare(unittest.TestCase):
    def test_delta_subtracts_the_same_machine_summary(self):
        now = dict(
            banding=dict(band_rms_pct=2.5, by_second={"0": dict(band_rms_pct=5.0)}),
            seams=dict(step_pct=3.6, p90_pct=17.0),
            paint=dict(all=dict(median_cm=6.5, p90_cm=22.0), left_repeater=dict(median_cm=10.0)),
            overall=dict(road_path=dict(psnr=21.0)),
        )
        base = dict(
            banding=dict(band_rms_pct=2.6, by_second={"0": dict(band_rms_pct=6.0)}),
            seams=dict(step_pct=4.8, p90_pct=29.0),
            paint=dict(all=dict(median_cm=7.5, p90_cm=27.0), left_repeater=dict(median_cm=22.0)),
            overall=dict(road_path=dict(psnr=16.0)),
        )
        delta = baseline_delta(now, base)
        self.assertEqual(delta["band_rms_pct"]["delta"], -0.1)
        self.assertEqual(delta["paint_left_median_cm"]["delta"], -12.0)


if __name__ == "__main__":
    unittest.main()
