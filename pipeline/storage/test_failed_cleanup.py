"""Manual cleanup --failed: dry-run by default, safeguards unchanged."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))
from transactions import lock

from pipeline.storage.cleanup import cleanup
from pipeline.storage.manifest import (
    load_manifest,
    record_file,
    record_written,
    refresh_manifest,
    save_manifest,
)
from pipeline.storage.workspace import mark_encoded, mark_failed, prepare_run

GB = 1024 ** 3


def ok_usage():
    return {
        "total": 200 * GB,
        "used": 50 * GB,
        "free": 150 * GB,
        "used_pct": 25.0,
        "free_gb": 150.0,
    }


class FailedCleanup(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.footage = Path(self.tmp.name) / "clips"
        self.footage.mkdir()
        self.clip = self.footage / "front.mp4"
        self.clip.write_bytes(b"source-clip")
        self.run = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )["path"]
        self.frame = self.run / "frames" / "0001.png"
        self.frame.parent.mkdir()
        self.frame.write_bytes(b"frame")
        record_written(self.frame)
        refresh_manifest(self.run)

    def tearDown(self):
        self.tmp.cleanup()

    def _age(self, path, hours):
        old = time.time() - hours * 3600
        os.utime(path, (old, old), follow_symlinks=False)
        refresh_manifest(self.run)

    def test_default_cleanup_keeps_aged_failed_scratch(self):
        mark_failed(self.run)
        self._age(self.frame, 25)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertEqual(self.frame.read_bytes(), b"frame")
        self.assertTrue(self.clip.is_file())

    def test_failed_flag_without_apply_is_dry_run(self):
        mark_failed(self.run)
        self._age(self.frame, 25)
        result = cleanup(runs_root=self.root, apply=False, failed=True, now=time.time())
        self.assertFalse(result["apply"])
        self.assertTrue(result["failed"])
        self.assertEqual(self.frame.read_bytes(), b"frame")
        reported = result["runs"][0]["reported"]
        self.assertTrue(any(item["path"] == "frames/0001.png" for item in reported))

    def test_failed_apply_deletes_aged_recorded_scratch(self):
        mark_failed(self.run)
        self._age(self.frame, 25)
        cleanup(runs_root=self.root, apply=True, failed=True, now=time.time())
        self.assertFalse(self.frame.exists())
        self.assertTrue(self.clip.is_file())
        self.assertTrue((self.run / "run-manifest.json").is_file())

    def test_failed_apply_keeps_fresh_scratch(self):
        mark_failed(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, failed=True)
        self.assertEqual(self.frame.read_bytes(), b"frame")

    def test_failed_apply_keeps_unknown_secret_and_source(self):
        notes = self.run / "frames" / "notes.txt"
        secret = self.run / "frames" / "id_rsa"
        notes.write_bytes(b"late notes")
        secret.write_bytes(b"synthetic-key")
        mark_failed(self.run)
        self._age(self.frame, 25)
        cleanup(runs_root=self.root, apply=True, failed=True, now=time.time())
        self.assertFalse(self.frame.exists())
        self.assertEqual(notes.read_bytes(), b"late notes")
        self.assertEqual(secret.read_bytes(), b"synthetic-key")
        self.assertTrue(self.clip.is_file())
        origins = {
            entry["path"]: entry.get("origin")
            for entry in load_manifest(self.run)["files"]
        }
        self.assertEqual(origins["frames/notes.txt"], "unknown")

    def test_failed_apply_keeps_locked_run(self):
        mark_failed(self.run)
        self._age(self.frame, 25)
        with lock(self.run / "runner.lock", False, {"pid": os.getpid()}, drive="demo"):
            cleanup(runs_root=self.root, apply=True, failed=True, now=time.time())
            self.assertEqual(self.frame.read_bytes(), b"frame")

    def test_failed_apply_unlinks_symlink_only(self):
        outside = Path(self.tmp.name) / "outside.bin"
        outside.write_bytes(b"keep-me")
        link = self.run / "frames" / "escape.png"
        link.symlink_to(outside)
        old = time.time() - 25 * 3600
        os.utime(link, (old, old), follow_symlinks=False)
        save_manifest(self.run, record_file(self.run, link))
        mark_failed(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, failed=True, now=time.time())
        self.assertFalse(link.exists())
        self.assertEqual(outside.read_bytes(), b"keep-me")

    def test_failed_flag_skips_a_completed_run(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, failed=True)
        self.assertEqual(self.frame.read_bytes(), b"frame")

    def test_only_run_leftovers_need_the_failed_flag(self):
        mark_encoded(self.run, only="ingest")
        self._age(self.frame, 25)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertEqual(self.frame.read_bytes(), b"frame")
        cleanup(runs_root=self.root, apply=True, failed=True, now=time.time())
        self.assertFalse(self.frame.exists())
        self.assertTrue(self.clip.is_file())


if __name__ == "__main__":
    unittest.main()
