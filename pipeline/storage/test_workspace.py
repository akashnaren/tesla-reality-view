"""Run workspace and temp-file manifest. Temp dirs and synthetic files only."""

import os
import tempfile
import unittest
from pathlib import Path

from pipeline.storage.disk import DiskPressureStop, source_bytes
from pipeline.storage.manifest import load_manifest, refresh_manifest, save_manifest
from pipeline.storage.paths import PathEscape
from pipeline.storage.workspace import (
    locate_run,
    mark_encoded,
    prepare_run,
    resume_base,
    should_mark_encoded,
)

GB = 1024 ** 3


def ok_usage():
    return {
        "total": 200 * GB,
        "used": 50 * GB,
        "free": 150 * GB,
        "used_pct": 25.0,
        "free_gb": 150.0,
    }


class Workspace(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.footage = Path(self.tmp.name) / "clips"
        self.footage.mkdir()
        self.clip = self.footage / "front.mp4"
        self.clip.write_bytes(b"synthetic-clip")

    def tearDown(self):
        self.tmp.cleanup()

    def test_creates_run_dir_and_manifest(self):
        result = prepare_run(
            "millbrae",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        run_path = result["path"]
        self.assertTrue(run_path.is_dir())
        self.assertEqual(run_path, self.root / "millbrae")
        manifest = load_manifest(run_path)
        self.assertEqual(manifest["run_id"], "millbrae")
        self.assertIn(str(self.clip), manifest["source_clips"])
        self.assertTrue((run_path / "run-manifest.json").is_file())
        recorded = {entry["path"] for entry in manifest["files"]}
        self.assertIn("run-manifest.json", recorded)

    def test_records_temp_files_created_later(self):
        result = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        frame = result["path"] / "frames" / "0001.png"
        frame.parent.mkdir()
        frame.write_bytes(b"png-bytes")
        manifest = refresh_manifest(result["path"])
        kinds = {entry["path"]: entry["kind"] for entry in manifest["files"]}
        self.assertEqual(kinds["frames/0001.png"], "frame")

    def test_source_clips_are_listed_and_left_in_place(self):
        prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        self.assertTrue(self.clip.is_file())
        self.assertEqual(self.clip.read_bytes(), b"synthetic-clip")

    def test_hard_stop_refuses_to_create_a_running_workspace_write(self):
        stop = {
            "total": 200 * GB,
            "used": 180 * GB,
            "free": 20 * GB,
            "used_pct": 90.0,
            "free_gb": 20.0,
        }
        with self.assertRaises(DiskPressureStop):
            prepare_run(
                "demo",
                footage=self.footage,
                root=self.root,
                usage=stop,
                estimated_working_space=1,
            )

    def test_locate_run_finds_cache_workspace(self):
        prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        found = locate_run("demo", root=self.root)
        self.assertEqual(found, self.root / "demo")

    def test_does_not_record_install_symlink_targets(self):
        result = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        outside = Path(self.tmp.name) / "pipeline-src"
        outside.mkdir()
        (outside / "secret.py").write_text("print(1)\n")
        (result["path"] / "pipeline").symlink_to(outside, target_is_directory=True)
        manifest = refresh_manifest(result["path"])
        paths = {entry["path"] for entry in manifest["files"]}
        self.assertNotIn("pipeline/secret.py", paths)
        self.assertTrue((outside / "secret.py").is_file())

    def test_env_override_sets_work_root(self):
        from pipeline.storage.config import work_root

        override = str(self.root)
        self.assertEqual(
            work_root(env={"RS_WORK_ROOT": override}),
            Path(override),
        )

    def test_h1_symlinked_run_dir_does_not_write_outside(self):
        outside = Path(self.tmp.name) / "outside-workspace"
        outside.mkdir()
        (self.root).mkdir(exist_ok=True)
        (self.root / "demo").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(PathEscape):
            prepare_run(
                "demo",
                footage=self.footage,
                root=self.root,
                usage=ok_usage(),
                estimated_working_space=1,
            )
        self.assertFalse((outside / "run-manifest.json").exists())
        self.assertEqual(list(outside.iterdir()), [])

    def test_h5_locate_run_rejects_dotdot(self):
        prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        with self.assertRaises(ValueError):
            locate_run("../demo", root=self.root)

    def test_m3_resume_uses_legacy_work_drives(self):
        legacy_home = Path(self.tmp.name) / "install"
        legacy = legacy_home / "work/drives" / "demo"
        legacy.mkdir(parents=True)
        (legacy / "manifest.json").write_text('{"workspace": "legacy"}\n')
        result = resume_base(
            "demo",
            footage=self.footage,
            root=self.root,
            legacy_home=legacy_home,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        self.assertEqual(result["path"], legacy)
        self.assertTrue(result.get("legacy"))
        self.assertFalse((self.root / "demo").exists())
        self.assertTrue((legacy / "manifest.json").is_file())

    def test_m5_prepare_refuses_override_without_test_flag(self):
        os.environ.pop("RS_STORAGE_TEST", None)
        with self.assertRaises(PathEscape):
            prepare_run(
                "demo",
                footage=self.footage,
                root=self.root,
                usage=ok_usage(),
                estimated_working_space=1,
            )

    def test_m6_render_mp4_is_classified_final(self):
        from pipeline.storage.manifest import classify_kind

        self.assertEqual(classify_kind("out/render.mp4"), "final")
        self.assertEqual(classify_kind("export/final.mp4"), "final")
        self.assertEqual(classify_kind("clips/front.mp4"), "scratch")
        self.assertEqual(classify_kind("releases/preview-1/map.json"), "published")

    def test_r2_only_runs_do_not_mark_encoded(self):
        self.assertFalse(should_mark_encoded("inventory"))
        self.assertTrue(should_mark_encoded(None))
        result = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        mark_encoded(result["path"], only="inventory")
        manifest = load_manifest(result["path"])
        self.assertEqual(manifest["status"], "running")
        self.assertFalse(manifest.get("real_render"))

    def test_hard_linked_manifest_write_does_not_clobber_outside_file(self):
        result = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        outside = Path(self.tmp.name) / "outside-manifest.json"
        outside.write_bytes(b'{"keep": true}\n')
        manifest_path = result["path"] / "run-manifest.json"
        manifest_path.unlink()
        os.link(outside, manifest_path)
        save_manifest(result["path"], {"run_id": "demo", "status": "running", "files": []})
        self.assertEqual(outside.read_bytes(), b'{"keep": true}\n')
        self.assertEqual(load_manifest(result["path"])["run_id"], "demo")

    def test_symlink_manifest_is_refused(self):
        result = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        outside = Path(self.tmp.name) / "forged-manifest.json"
        outside.write_text('{"run_id":"demo","status":"encoded","files":[]}\n')
        manifest_path = result["path"] / "run-manifest.json"
        manifest_path.unlink()
        manifest_path.symlink_to(outside)
        with self.assertRaises(PathEscape):
            load_manifest(result["path"])
        self.assertEqual(outside.read_text(), '{"run_id":"demo","status":"encoded","files":[]}\n')

    def test_prepare_run_refuses_symlink_logs_directory(self):
        result = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        logs = result["path"] / "logs"
        logs.rmdir()
        outside = Path(self.tmp.name) / "outside-logs"
        outside.mkdir()
        logs.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(PathEscape):
            prepare_run(
                "demo",
                footage=self.footage,
                root=self.root,
                usage=ok_usage(),
                estimated_working_space=1,
            )
        self.assertTrue(logs.is_symlink())
        self.assertEqual(list(outside.iterdir()), [])

    def test_symlink_index_is_refused(self):
        self.root.mkdir()
        outside = Path(self.tmp.name) / "stolen-index.json"
        outside.write_text('{"stolen": true}\n')
        (self.root / "by-name.json").symlink_to(outside)
        with self.assertRaises(PathEscape):
            prepare_run(
                "demo",
                footage=self.footage,
                root=self.root,
                usage=ok_usage(),
                estimated_working_space=1,
            )
        self.assertEqual(outside.read_text(), '{"stolen": true}\n')

    def test_l2_source_scan_does_not_follow_dir_symlink(self):
        outside = Path(self.tmp.name) / "outside-clips"
        outside.mkdir()
        (outside / "hidden.mp4").write_bytes(b"secret-bytes")
        (self.footage / "escape").symlink_to(outside, target_is_directory=True)
        self.assertEqual(source_bytes(self.footage), len(b"synthetic-clip"))

    def test_prepare_does_not_adopt_unknown_files(self):
        self.root.mkdir()
        existing = self.root / "existing"
        existing.mkdir()
        notes = existing / "notes.txt"
        notes.write_bytes(b"pre-existing")
        prepare_run(
            "existing",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        manifest = load_manifest(existing)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["notes.txt"], "unknown")
        self.assertTrue(notes.is_file())

    def test_refresh_does_not_readopt_a_changed_file(self):
        result = prepare_run(
            "changed",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        run = result["path"]
        frame = run / "frames" / "frame.png"
        frame.parent.mkdir()
        frame.write_bytes(b"generated")
        refresh_manifest(run)
        before = next(
            entry for entry in load_manifest(run)["files"] if entry["path"] == "frames/frame.png"
        )
        frame.unlink()
        frame.write_bytes(b"user replacement")
        refresh_manifest(run)
        after = next(
            entry for entry in load_manifest(run)["files"] if entry["path"] == "frames/frame.png"
        )
        self.assertEqual(after.get("origin"), "unknown")
        self.assertEqual(after.get("sha256"), before.get("sha256"))
        self.assertEqual(frame.read_bytes(), b"user replacement")
        refresh_manifest(run)
        again = next(
            entry for entry in load_manifest(run)["files"] if entry["path"] == "frames/frame.png"
        )
        self.assertEqual(again.get("origin"), "unknown")
        self.assertEqual(again.get("sha256"), before.get("sha256"))


if __name__ == "__main__":
    unittest.main()
