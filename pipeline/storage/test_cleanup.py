"""Cleanup safety: dry-run, TTLs, path escapes, symlinks, partial failures."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from pipeline.storage.cleanup import cleanup, prune_expired_failed_scratch, safe_delete
from pipeline.storage.drive_proof import verify_drive_proof
from pipeline.storage.export import export_final
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import load_manifest, refresh_manifest, save_manifest
from pipeline.storage.workspace import mark_encoded, mark_failed, prepare_run

GB = 1024 ** 3
FOLDER = "1BSIyv2Bo5FGz_hoFWsT9-UBQt_Vvqypg"


def ok_usage():
    return {
        "total": 200 * GB,
        "used": 50 * GB,
        "free": 150 * GB,
        "used_pct": 25.0,
        "free_gb": 150.0,
    }


class CleanupSafety(unittest.TestCase):
    def setUp(self):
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
        refresh_manifest(self.run)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dry_run_default_does_not_delete(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        result = cleanup(runs_root=self.root, apply=False)
        self.assertTrue(self.frame.is_file())
        self.assertFalse(result["apply"])
        actions = result["runs"][0]["reported"]
        self.assertTrue(any(item["path"] == "frames/0001.png" for item in actions))

    def test_apply_deletes_scratch_after_clean_encode(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        result = cleanup(runs_root=self.root, apply=True)
        self.assertTrue(result["ok"])
        self.assertFalse(self.frame.exists())
        self.assertTrue(self.clip.is_file())
        self.assertTrue((self.run / "run-manifest.json").is_file())

    def test_failed_scratch_kept_until_24h(self):
        mark_failed(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(self.frame.is_file())
        old = time.time() - 25 * 3600
        os.utime(self.frame, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertFalse(self.frame.exists())
        self.assertTrue(self.clip.is_file())

    def test_source_clip_inside_manifest_is_never_deleted(self):
        sneaky = self.run / "copied-source.mp4"
        sneaky.write_bytes(self.clip.read_bytes())
        manifest = load_manifest(self.run)
        manifest["source_clips"].append(str(sneaky))
        save_manifest(self.run, manifest)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(sneaky.is_file())
        self.assertTrue(self.clip.is_file())

    def test_symlink_to_outside_file_unlinks_link_only(self):
        outside = Path(self.tmp.name) / "outside.bin"
        outside.write_bytes(b"keep-me")
        link = self.run / "frames" / "escape.png"
        link.symlink_to(outside)
        refresh_manifest(self.run)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertFalse(link.exists())
        self.assertTrue(outside.is_file())
        self.assertEqual(outside.read_bytes(), b"keep-me")

    def test_manifest_path_escape_is_refused(self):
        outside = self.root / "outside.bin"
        outside.write_bytes(b"keep-me")
        manifest = load_manifest(self.run)
        manifest["files"].append(
            {
                "path": "../outside.bin",
                "kind": "frame",
                "bytes": 7,
                "mtime": time.time(),
            }
        )
        save_manifest(self.run, manifest)
        mark_encoded(self.run)
        result = cleanup(runs_root=self.root, apply=True)
        self.assertTrue(outside.is_file())
        refused = result["runs"][0]["refused"]
        self.assertTrue(any(item["path"] == "../outside.bin" for item in refused))

    def test_partial_failure_keeps_going_and_reports(self):
        other = self.run / "frames" / "0002.png"
        other.write_bytes(b"frame2")
        mark_encoded(self.run)
        refresh_manifest(self.run)

        real_unlink = Path.unlink

        def flaky(self_path, *args, **kwargs):
            if self_path.name == "0001.png":
                raise OSError("simulated unlink failure")
            return real_unlink(self_path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", flaky):
            result = cleanup(runs_root=self.root, apply=True)
        self.assertFalse(result["ok"])
        self.assertTrue(self.frame.is_file())
        self.assertFalse(other.exists())
        self.assertTrue(result["runs"][0]["failures"])

    def test_final_video_is_report_only_after_proof(self):
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)
        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
        )
        refresh_manifest(self.run)
        result = cleanup(runs_root=self.root, apply=True)
        self.assertTrue(local.is_file())
        reported = result["runs"][0]["reported"]
        self.assertTrue(any(item["kind"] == "final" for item in reported))

    def test_intermediates_wait_for_drive_proof(self):
        mesh = self.run / "mesh" / "road.ply"
        mesh.parent.mkdir()
        mesh.write_bytes(b"ply")
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(mesh.is_file())

    def test_safe_delete_refuses_outside_path(self):
        outside = Path(self.tmp.name) / "outside.bin"
        outside.write_bytes(b"x")
        manifest = load_manifest(self.run)
        with self.assertRaises(Exception):
            safe_delete(outside, self.run, manifest)
        self.assertTrue(outside.is_file())

    def test_warn_prune_only_expired_failed_scratch(self):
        mark_failed(self.run)
        refresh_manifest(self.run)
        prune_expired_failed_scratch(self.root, apply=True)
        self.assertTrue(self.frame.is_file())

    def test_model_weight_cap_is_unset(self):
        from pipeline.storage.config import load_config

        cfg = load_config()
        self.assertIsNone(cfg["model_weight_size_cap_bytes"])
        self.assertEqual(cfg["ttl_model_weights_days"], 30)
        result = cleanup(runs_root=self.root, apply=False)
        self.assertEqual(result["model_weights"]["action"], "report")
        self.assertIsNone(result["model_weights"]["size_cap_bytes"])


if __name__ == "__main__":
    unittest.main()
