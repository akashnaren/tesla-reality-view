"""Resume cache check for per-stage hash files. No footage, GPS, or render.

    python -m pipeline.run.test_stage_cache
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent


def _drive():
    if str(RUN) not in sys.path:
        sys.path.insert(0, str(RUN))
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import drive

    return drive


def _write(path, data=b"fixture\n"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())


def _jpeg(path, size=(32, 24)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (40, 40, 40)).save(path, format="JPEG", quality=90)


class StageHashCache(unittest.TestCase):
    def test_declared_outputs_are_unique(self):
        drive = _drive()
        seen = {}
        for stage, paths in drive.ART.items():
            for path in paths:
                self.assertNotIn(path, seen, f"{path} declared by {seen.get(path)} and {stage}")
                seen[path] = stage
        self.assertEqual(seen["work/run/stage-hashes/poses.json"], "poses")
        self.assertEqual(seen["work/run/stage-hashes/road.json"], "road")
        self.assertEqual(seen["work/run/stage-hashes/atlas.json"], "atlas")
        self.assertNotIn("work/run/stage-hashes.json", seen)

    def test_export_skips_change_the_atlas_cache_key(self):
        drive = _drive()
        base = drive.atlas_skip_inputs({})
        self.assertEqual(
            base,
            dict(
                skip_dilate_opaque="0",
                skip_repeater_exposure="0",
                skip_neutralize_asphalt="0",
            ),
        )
        for env_name, key in (
            ("TRV_SKIP_DILATE_OPAQUE", "skip_dilate_opaque"),
            ("TRV_SKIP_REPEATER_EXPOSURE", "skip_repeater_exposure"),
            ("TRV_SKIP_NEUTRALIZE_ASPHALT", "skip_neutralize_asphalt"),
        ):
            changed = drive.atlas_skip_inputs({env_name: "1"})
            self.assertEqual(changed[key], "1")
            self.assertNotEqual(
                drive.digest(["atlas", {"flatfield": "auto", **base}]),
                drive.digest(["atlas", {"flatfield": "auto", **changed}]),
            )

    def test_lane_lock_and_repeater_align_change_the_atlas_cache_key(self):
        drive = _drive()
        base = drive.atlas_env_inputs({})
        self.assertEqual(base["lane_lock"], "0")
        self.assertEqual(base["repeater_align"], "0")
        self.assertEqual(drive.atlas_env_inputs({"GT_LANE_LOCK": "0"})["lane_lock"], "0")
        self.assertEqual(
            drive.atlas_env_inputs({"GT_REPEATER_ALIGN": "yes"})["repeater_align"], "0"
        )
        for env_name, key in (
            ("GT_LANE_LOCK", "lane_lock"),
            ("GT_REPEATER_ALIGN", "repeater_align"),
        ):
            changed = drive.atlas_env_inputs({env_name: "1"})
            self.assertEqual(changed[key], "1")
            self.assertNotEqual(
                drive.digest(["atlas", {"flatfield": "auto", **base}]),
                drive.digest(["atlas", {"flatfield": "auto", **changed}]),
            )

    def test_rs_cams_changes_the_atlas_cache_key(self):
        drive = _drive()
        base = drive.atlas_env_inputs({})
        self.assertEqual(base["cams"], "4")
        for spelling in ("4", "", "yes"):
            same = drive.atlas_env_inputs({"RS_CAMS": spelling})
            self.assertEqual(same["cams"], "4")
            self.assertEqual(
                drive.digest(["atlas", {"flatfield": "auto", **base}]),
                drive.digest(["atlas", {"flatfield": "auto", **same}]),
            )
        changed = drive.atlas_env_inputs({"RS_CAMS": "6"})
        self.assertEqual(changed["cams"], "6")
        self.assertNotEqual(
            drive.digest(["atlas", {"flatfield": "auto", **base}]),
            drive.digest(["atlas", {"flatfield": "auto", **changed}]),
        )

    def test_fixture_rerun_keeps_every_stage_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "install"
            footage = Path(tmp) / "clips"
            self._install(home, footage)
            env = dict(
                os.environ,
                RS_INSTALL=str(home),
                PYTHONPATH=str(REPO),
                RS_VIEWER_URL="http://127.0.0.1:9",
                # The fixture is synthetic. The Mac render gate stays in force
                # for real footage; this override is the test-only path.
                RS_ALLOW_NON_MAC_RENDER="1",
                RS_STORAGE_TEST="1",
                # Host free space must not fail this synthetic resume. The
                # fixture stays small; the injected volume is the disk check.
                RS_STORAGE_TEST_USAGE=(
                    '{"total": 214748364800, "used": 53687091200, '
                    '"free": 161061273600, "used_pct": 25, "free_gb": 150}'
                ),
            )
            self._seed(home, footage, env)
            first = self._resume(home, footage, env)
            second = self._resume(home, footage, env)
            for stage in _drive().PREVIEW:
                self.assertIn(f"{stage} cached", first)
                self.assertIn(f"{stage} cached", second)
            self.assertNotIn("FAILED", first)
            self.assertNotIn("FAILED", second)
            manifest = json.loads((home / "work/drives/fixture/manifest.json").read_text())
            root = Path(manifest["workspace"])
            report = []
            drive = _drive()
            cwd = Path.cwd()
            try:
                os.chdir(root)
                for stage in drive.PREVIEW:
                    signs, hashes = drive.validate(root, stage)
                    receipt = manifest["stages"][stage]
                    self.assertEqual(receipt["status"], "done")
                    self.assertEqual(signs, receipt["signatures"])
                    self.assertEqual(hashes, receipt["content_sha256"])
                    report.append(f"{stage} valid")
            finally:
                os.chdir(cwd)
            print("\n".join(report))
            self.assertEqual(report, [f"{stage} valid" for stage in drive.PREVIEW])
            self.assertFalse((root / "work/run/stage-hashes.json").exists())
            poses = json.loads((root / "work/run/stage-hashes/poses.json").read_text())
            road = json.loads((root / "work/run/stage-hashes/road.json").read_text())
            atlas = json.loads((root / "work/run/stage-hashes/atlas.json").read_text())
            self.assertEqual(set(poses), {"cross_tracks", "offline_fit", "offline_poses"})
            self.assertEqual(set(road), {"road_trajectory", "road_trajectory_causal"})
            self.assertEqual(
                set(atlas),
                {"align_frames", "first_atlas", "rig_after", "rig_before"},
            )

    def _install(self, home, footage):
        home.mkdir()
        footage.mkdir()
        (home / "pipeline").symlink_to(REPO / "pipeline", target_is_directory=True)
        (home / ".venv/bin").mkdir(parents=True)
        (home / ".venv/bin/python").symlink_to(sys.executable)
        (home / "envs").mkdir()
        (home / "third_party").mkdir()
        _write(footage / "clip.mp4", b"synthetic-clip\n")

    def _seed(self, home, footage, env):
        os.environ["RS_INSTALL"] = str(home)
        drive = _drive()
        drive.HOME = home
        name = "fixture"
        src = footage.resolve()
        params = dict(footage=str(src), window=None, name=name)
        raw = drive.digest(
            [
                (str(q.relative_to(src)), q.stat().st_size, q.stat().st_mtime_ns)
                for q in sorted(src.rglob("*.mp4"))
            ]
        )
        base = home / "work/drives" / name
        root = base / drive.digest([params, raw])[:16]
        base.mkdir(parents=True)
        drive.initialize(root)
        root = root.resolve()
        self._outputs(root, home)
        upstream = raw
        stages = {}
        for stage in drive.PREVIEW:
            inputs = {"preceding_outputs": upstream, "raw_inventory": raw}
            if stage in ("inventory", "calibration"):
                rig = home / "calib/rig.json"
                inputs["installed_rig"] = (
                    drive.sig(rig) if rig.is_file() else {"missing": True}
                )
            if stage == "atlas":
                inputs["flatfield"] = "auto"
                inputs.update(drive.atlas_env_inputs(env))
            if stage == "calibration":
                masks = home / "calib/masks"
                inputs["installed_masks"] = (
                    drive.sig(masks) if masks.exists() else {"missing": True}
                )
                inputs["rig_mode"] = "verify"
            key = drive.digest([stage, inputs, params, drive.sources(stage)])
            signs, hashes = drive.validate(root, stage)
            stages[stage] = dict(
                status="done",
                key=key,
                signatures=signs,
                content_sha256=hashes,
                outputs=drive.ART[stage],
            )
            upstream = drive.digest([key, signs])
        manifest = dict(
            workspace=str(root),
            fingerprint=drive.digest([params, raw]),
            parameters=params,
            quality="preview",
            rig_mode="verify",
            stages=stages,
        )
        (base / "manifest.json").write_text(json.dumps(manifest))

    def _outputs(self, root, home):
        from pipeline.common.cams import CAMS

        inventory = dict(
            clips=["clip.mp4"],
            windows=[[0.0, 1.0]],
            counts={cam: 2 for cam in CAMS},
            window=[0.0, 1.0],
        )
        (root / "inventory.json").write_text(json.dumps(inventory))
        t = np.array([0.0, 0.5])
        (root / "data/drive").mkdir(parents=True, exist_ok=True)
        np.savez(
            root / "data/drive/timeline.npz",
            t=t,
            speed=np.array([1.0, 1.0]),
            x=np.array([0.0, 0.5]),
            y=np.array([0.0, 0.0]),
            yaw=np.array([0.0, 0.0]),
        )
        (root / "data/drive/meta.json").write_text(
            json.dumps(dict(cams=list(CAMS), sizes={cam: [32, 24] for cam in CAMS}))
        )
        for cam in CAMS:
            rows = [dict(n=n, t=float(stamp)) for n, stamp in enumerate(t)]
            (root / f"data/drive/cams/{cam}.json").parent.mkdir(parents=True, exist_ok=True)
            (root / f"data/drive/cams/{cam}.json").write_text(json.dumps(rows))
            for n in (0, 1):
                _jpeg(root / f"data/drive/frames/{cam}/{n:06d}.jpg")
        for path in (
            "calib/rig.json",
            "calib/masks/front.png",
            "work/calib/verification.json",
            "poses/ego_causal_v1.npz",
            "work/poses/schedule.npz",
            "work/poses/hold.npz",
            "work/road/causal-lag.npy",
            "maps/ground-work/live-height.npy",
            "maps/ground-work/stitched-height.npy",
            "work/run/preview-keys.json",
            "depth/keyframes.json",
            "masks/front.png",
            "photo/stitched.npz",
            "photo/live-v2.npz",
            "photo/ground-v2-tone.npz",
            "work/photo/schedule.npz",
            "scene/road-live-v2/map.json",
            "scene/road-stitched-v2/map.json",
            "photo/stitched-ground-v2.npz",
            "work/run/atlas/ground.json",
            "work/run/atlas-report/verified.json",
            "work/run/objects/placeholder.json",
            "work/run/objects.json",
            "work/run/atlas-state/observations.json",
        ):
            _write(root / path)
        (root / "calib/rig.json").write_text('{"cameras":{}}\n')
        for path in (
            "work/poses/cross-tracks.npz",
            "poses/ego_v1.npz",
            "work/poses/offline-fit.npz",
            "poses/ego.npz",
            "poses/ego_causal.npz",
        ):
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dest, value=np.array([1.0, 2.0]))
        (root / "work/run/atlas-state/observations.json").write_text("[]\n")
        cwd = Path.cwd()
        try:
            os.chdir(root)
            from pipeline.common.stage_hashes import (
                record_poses,
                record_rig_after,
                record_road,
                snapshot_alignment_inputs,
            )

            record_poses()
            poses_bytes = (root / "work/run/stage-hashes/poses.json").read_bytes()
            record_road()
            road_bytes = (root / "work/run/stage-hashes/road.json").read_bytes()
            self.assertEqual(
                (root / "work/run/stage-hashes/poses.json").read_bytes(),
                poses_bytes,
            )
            snapshot_alignment_inputs()
            record_rig_after()
            self.assertEqual(
                (root / "work/run/stage-hashes/poses.json").read_bytes(),
                poses_bytes,
            )
            self.assertEqual(
                (root / "work/run/stage-hashes/road.json").read_bytes(),
                road_bytes,
            )
        finally:
            os.chdir(cwd)
        release = home / "releases/fixture"
        _write(release / "index.json")
        scene = home / "scene"
        scene.mkdir()
        (scene / "fixture").symlink_to(release)
        published = dict(
            url="http://127.0.0.1/fixture",
            name="fixture",
            directory=str(release),
            content_sha256=_drive().content_signature(release),
        )
        (root / "work/run/published.json").write_text(json.dumps(published))

    def _resume(self, home, footage, env):
        proc = subprocess.run(
            [
                sys.executable,
                str(RUN / "drive.py"),
                "run",
                str(footage),
                "--name",
                "fixture",
                "--rig",
                "verify",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise AssertionError(proc.stdout + proc.stderr)
        return proc.stdout + proc.stderr


if __name__ == "__main__":
    unittest.main()
