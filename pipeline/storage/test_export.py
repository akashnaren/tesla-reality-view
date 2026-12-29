"""Export marks a synthetic final render ready for Drive. Temp dirs only."""

import os
import tempfile
import unittest
from pathlib import Path

from pipeline.storage.export import ExportError, export_final, export_run
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import load_manifest
from pipeline.storage.paths import PathEscape
from pipeline.storage.workspace import prepare_run

GB = 1024 ** 3


def ok_usage():
    return {
        "total": 200 * GB,
        "used": 50 * GB,
        "free": 150 * GB,
        "used_pct": 25.0,
        "free_gb": 150.0,
    }


class ExportFinal(unittest.TestCase):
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
        self.final = Path(self.tmp.name) / "final.mp4"
        self.final.write_bytes(b"final-render-bytes")

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_marks_ready_and_hashes_the_copy(self):
        record = export_final(self.run, self.final)
        self.assertTrue(record["ready_for_drive"])
        dest = self.run / "export" / "final.mp4"
        self.assertTrue(dest.is_file())
        self.assertEqual(dest.read_bytes(), b"final-render-bytes")
        hashes = file_hashes(dest)
        self.assertEqual(record["md5"], hashes["md5"])
        self.assertEqual(record["size"], hashes["size"])
        manifest = load_manifest(self.run)
        self.assertEqual(manifest["status"], "ready_for_drive")
        self.assertTrue(self.final.is_file())
        self.assertTrue(self.clip.is_file())

    def test_source_clip_cannot_be_exported(self):
        with self.assertRaises(ExportError):
            export_final(self.run, self.clip)
        self.assertTrue(self.clip.is_file())

    def test_empty_final_is_refused(self):
        empty = Path(self.tmp.name) / "empty.mp4"
        empty.write_bytes(b"")
        with self.assertRaises(ExportError):
            export_final(self.run, empty)

    def test_protected_path_is_refused(self):
        from unittest import mock

        with mock.patch("pipeline.storage.export.is_protected", return_value=True):
            with self.assertRaises(ExportError):
                export_final(self.run, self.final)
        self.assertTrue(self.final.is_file())

    def test_h2_export_dir_symlink_does_not_overwrite_outside_file(self):
        downloads = Path(self.tmp.name) / "Downloads"
        downloads.mkdir()
        precious = downloads / "final.mp4"
        precious.write_bytes(b"precious-user-video")
        (self.run / "export").symlink_to(downloads, target_is_directory=True)
        with self.assertRaises(PathEscape):
            export_final(self.run, self.final)
        self.assertEqual(precious.read_bytes(), b"precious-user-video")
        self.assertTrue(self.clip.is_file())

    def test_r1_hard_linked_export_dest_does_not_overwrite_downloads(self):
        downloads = Path(self.tmp.name) / "Downloads"
        downloads.mkdir()
        precious = downloads / "precious.mp4"
        precious.write_bytes(b"precious-user-video")
        export_dir = self.run / "export"
        export_dir.mkdir()
        dest = export_dir / "final.mp4"
        os.link(precious, dest)
        export_final(self.run, self.final, replace=True)
        self.assertEqual(precious.read_bytes(), b"precious-user-video")
        self.assertEqual(dest.read_bytes(), b"final-render-bytes")
        self.assertEqual(precious.stat().st_nlink, 1)

    def test_r1_hard_linked_export_dest_does_not_overwrite_source_clip(self):
        export_dir = self.run / "export"
        export_dir.mkdir()
        dest = export_dir / "final.mp4"
        os.link(self.clip, dest)
        export_final(self.run, self.final, replace=True)
        self.assertEqual(self.clip.read_bytes(), b"source-clip")
        self.assertEqual(dest.read_bytes(), b"final-render-bytes")

    def test_h5_export_run_rejects_dotdot(self):
        with self.assertRaises(ValueError):
            export_run("../escaped", self.final, root=self.root)
        escaped = Path(self.tmp.name) / "escaped"
        self.assertFalse((escaped / "export" / "final.mp4").exists())

    def test_secret_file_is_refused(self):
        secret = Path(self.tmp.name) / "credentials.json"
        secret.write_bytes(b'{"synthetic":"not a real secret"}')
        with self.assertRaises(ExportError):
            export_final(self.run, secret)
        self.assertFalse((self.run / "export" / "credentials.json").exists())

    def test_private_key_name_is_refused(self):
        secret = Path(self.tmp.name) / "id_rsa"
        secret.write_bytes(b"synthetic-key")
        with self.assertRaises(ExportError):
            export_final(self.run, secret)
        self.assertFalse((self.run / "export" / "id_rsa").exists())

    def test_existing_export_is_kept_without_replace(self):
        export_final(self.run, self.final)
        other = Path(self.tmp.name) / "second.mp4"
        other.write_bytes(b"second-render")
        with self.assertRaises(ExportError):
            export_final(self.run, other, filename="final.mp4")
        self.assertEqual((self.run / "export" / "final.mp4").read_bytes(), b"final-render-bytes")


if __name__ == "__main__":
    unittest.main()
