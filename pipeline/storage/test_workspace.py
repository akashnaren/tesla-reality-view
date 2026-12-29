"""Run workspace and temp-file manifest. Temp dirs and synthetic files only."""

import tempfile
import unittest
from pathlib import Path

from pipeline.storage.disk import DiskPressureStop
from pipeline.storage.manifest import load_manifest
from pipeline.storage.workspace import locate_run, prepare_run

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
        from pipeline.storage.manifest import refresh_manifest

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
        from pipeline.storage.manifest import refresh_manifest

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


if __name__ == "__main__":
    unittest.main()
