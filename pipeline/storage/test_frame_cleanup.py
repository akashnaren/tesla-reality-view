"""Extracted generation JPEGs: delete only recorded files after a verified export."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))

from transactions import begin, initialize, promote

from pipeline.storage.cleanup import cleanup
from pipeline.storage.drive_proof import verify_drive_proof
from pipeline.storage.export import export_final
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import load_manifest, record_written, refresh_manifest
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


class FrameCleanup(unittest.TestCase):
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

    def tearDown(self):
        self.tmp.cleanup()

    def _jpeg(self, generation, name="000001.jpg", payload=b"frame-jpeg"):
        path = (
            self.run
            / ".generations"
            / generation
            / "data"
            / "drive"
            / "frames"
            / "front"
            / name
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def _prove(self):
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)
        metadata = {
            "id": "drive-file-1",
            "parents": [FOLDER],
            "trashed": False,
            "size": str(hashes["size"]),
            "md5Checksum": hashes["md5"],
        }

        def fetcher(file_id):
            self.assertEqual(file_id, "drive-file-1")
            return {
                "id": "drive-file-1",
                "size": hashes["size"],
                "md5Checksum": hashes["md5"],
            }

        self.fetcher = fetcher
        verify_drive_proof(self.run, metadata, fetcher=fetcher)
        return local

    def _survive(self, path, payload):
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True, fetcher=getattr(self, "fetcher", None))
            self.assertEqual(path.read_bytes(), payload)

    def test_recorded_generation_jpeg_deleted_after_verified_export(self):
        stale = self._jpeg("old")
        record_written(stale)
        live = self._jpeg("live", payload=b"live-jpeg")
        record_written(live)
        (self.run / "current").symlink_to(self.run / ".generations" / "live")
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        self.assertFalse(stale.exists())
        self.assertEqual(live.read_bytes(), b"live-jpeg")
        self.assertTrue(self.clip.is_file())

    def test_unverified_export_keeps_recorded_generation_jpeg(self):
        stale = self._jpeg("old")
        record_written(stale)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")

    def test_unrecorded_secret_and_replaced_frames_survive(self):
        notes = self._jpeg("old", name="notes.txt", payload=b"late notes")
        secret = self._jpeg("old", name="id_rsa", payload=b"synthetic-key")
        replaced = self._jpeg("old", payload=b"pipeline-jpeg")
        record_written(replaced)
        replaced.write_bytes(b"user replacement")
        unrecorded = self._jpeg("old", name="000002.jpg", payload=b"user-jpeg")
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        self._survive(notes, b"late notes")
        self._survive(secret, b"synthetic-key")
        self._survive(replaced, b"user replacement")
        self._survive(unrecorded, b"user-jpeg")
        self.assertTrue(self.clip.is_file())

    def test_files_added_during_run_survive_repeated_cleanup(self):
        notes = self.run / "frames" / "notes.txt"
        secret = self.run / "frames" / "id_rsa"
        notes.parent.mkdir()
        notes.write_bytes(b"late notes")
        secret.write_bytes(b"synthetic-key")
        refresh_manifest(self.run)
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        self._survive(notes, b"late notes")
        self._survive(secret, b"synthetic-key")

    def test_files_added_after_encode_survive_repeated_cleanup(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        notes = self._jpeg("old", name="notes.txt", payload=b"after encode")
        secret = self._jpeg("old", name="id_rsa", payload=b"synthetic-key")
        self._prove()
        refresh_manifest(self.run)
        self._survive(notes, b"after encode")
        self._survive(secret, b"synthetic-key")

    def test_files_added_later_survive_repeated_cleanup(self):
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        notes = self._jpeg("old", name="notes.txt", payload=b"later notes")
        secret = self._jpeg("old", name="id_rsa", payload=b"synthetic-key")
        refresh_manifest(self.run)
        self._survive(notes, b"later notes")
        self._survive(secret, b"synthetic-key")

    def _drive_layout(self):
        fingerprint = self.run / "0123456789abcdef"
        initialize(fingerprint)
        ingest = begin(fingerprint, "ingest", ["data"])
        frames = ingest / "data" / "drive" / "frames" / "front"
        frames.mkdir(parents=True)
        jpeg = frames / "000001.jpg"
        jpeg.write_bytes(b"ingest-jpeg")
        meta = ingest / "data" / "drive" / "meta.json"
        meta.write_text('{"fps": 36}\n')
        record_written(jpeg)
        record_written(meta)
        promote(fingerprint, ingest)
        poses = begin(fingerprint, "poses", ["work/poses", "poses"])
        self.assertTrue((poses / "data").is_symlink())
        promote(fingerprint, poses)
        refresh_manifest(self.run)
        return jpeg, meta, poses

    def test_completed_drive_deletes_ingest_jpegs_after_verified_export(self):
        jpeg, meta, poses = self._drive_layout()
        unrecorded = jpeg.with_name("000002.jpg")
        unrecorded.write_bytes(b"user-jpeg")
        notes = jpeg.with_name("notes.txt")
        notes.write_bytes(b"frame notes")
        refresh_manifest(self.run)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(jpeg.read_bytes(), b"ingest-jpeg")
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        self.assertFalse(jpeg.exists())
        self.assertEqual(meta.read_text(), '{"fps": 36}\n')
        self.assertEqual(unrecorded.read_bytes(), b"user-jpeg")
        self.assertEqual(notes.read_bytes(), b"frame notes")
        self.assertTrue((poses / "data").is_symlink())
        self.assertTrue(self.clip.is_file())
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(
            origins[str(unrecorded.relative_to(self.run))],
            "unknown",
        )

    def test_resume_keeps_ingest_jpegs_a_later_stage_still_reads(self):
        jpeg, meta, _poses = self._drive_layout()
        self._prove()
        prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        self.assertEqual(jpeg.read_bytes(), b"ingest-jpeg")
        self.assertEqual(meta.read_text(), '{"fps": 36}\n')

    def test_failed_generation_jpeg_stays_without_verified_export(self):
        stale = self._jpeg("old")
        record_written(stale)
        mark_failed(self.run)
        refresh_manifest(self.run)
        old = time.time() - 25 * 3600
        os.utime(stale, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")
        self.assertTrue(self.clip.is_file())

    def test_failed_generation_jpeg_stays_past_24h(self):
        stale = self._jpeg("old")
        record_written(stale)
        mark_failed(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")
        old = time.time() - 25 * 3600
        os.utime(stale, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")
        self.assertTrue(self.clip.is_file())

    def test_only_run_keeps_jpeg_after_verified_export(self):
        stale = self._jpeg("old")
        record_written(stale)
        mark_encoded(self.run, only="ingest")
        self._prove()
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")
        manifest = load_manifest(self.run)
        self.assertEqual(manifest["status"], "drive_verified")
        self.assertFalse(manifest.get("encode_complete"))
        self.assertTrue(self.clip.is_file())

    def test_later_begin_clears_an_earlier_encode_complete_flag(self):
        stale = self._jpeg("old")
        record_written(stale)
        mark_encoded(self.run)
        self._prove()
        fingerprint = self.run / "0123456789abcdef"
        initialize(fingerprint)
        begin(fingerprint, "poses", ["work/poses", "poses"])
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")
        self.assertFalse(load_manifest(self.run).get("encode_complete"))

    def _scratch_and_align(self):
        scratch = self.run / "frames" / "0001.png"
        scratch.parent.mkdir()
        scratch.write_bytes(b"scratch-frame")
        record_written(scratch)
        align = self.run / "work" / "run" / "align-inputs" / "frames.json"
        align.parent.mkdir(parents=True)
        align.write_bytes(b"[]\n")
        record_written(align)
        return scratch, align

    def test_only_run_keeps_scratch_and_align_inputs_after_verified_proof(self):
        scratch, align = self._scratch_and_align()
        mark_encoded(self.run, only="ingest")
        self._prove()
        refresh_manifest(self.run)
        old = time.time() - 73 * 3600
        os.utime(scratch, (old, old))
        os.utime(align, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher, now=time.time())
        self.assertEqual(scratch.read_bytes(), b"scratch-frame")
        self.assertEqual(align.read_bytes(), b"[]\n")
        self.assertFalse(load_manifest(self.run).get("encode_complete"))
        self.assertTrue(self.clip.is_file())

    def test_completed_run_and_verified_proof_clean_scratch_and_aged_align_inputs(self):
        scratch, align = self._scratch_and_align()
        mark_encoded(self.run)
        self._prove()
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        self.assertFalse(scratch.exists())
        self.assertEqual(align.read_bytes(), b"[]\n")
        old = time.time() - 73 * 3600
        os.utime(align, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher, now=time.time())
        self.assertFalse(align.exists())
        self.assertTrue(self.clip.is_file())

    def test_ingest_validation_reextracts_cleaned_frames(self):
        root = self.run / "ingest-check"
        frames = root / "data" / "drive" / "frames" / "front"
        frames.mkdir(parents=True)
        (root / "data" / "drive" / "cams").mkdir(parents=True)
        (root / "inventory.json").write_text(
            '{"clips":[{"name":"clip"}],"windows":[[0,1]],"counts":{"front":2}}\n'
        )
        (root / "data" / "drive" / "meta.json").write_text(
            '{"cams":["front"],"sizes":{"front":[4,4]}}\n'
        )
        (root / "data" / "drive" / "cams" / "front.json").write_text(
            '[{"n":0,"t":0.0},{"n":1,"t":0.1}]\n'
        )
        np.savez(
            root / "data" / "drive" / "timeline.npz",
            t=np.array([0.0, 0.1]),
            speed=np.array([1.0, 1.0]),
            x=np.array([0.0, 0.1]),
            y=np.array([0.0, 0.0]),
            yaw=np.array([0.0, 0.0]),
        )
        for name in ("000000.jpg", "000001.jpg"):
            Image.new("RGB", (4, 4), (20, 40, 60)).save(frames / name, format="JPEG")
        for path in frames.glob("*.jpg"):
            path.unlink()

        def restore():
            frames.mkdir(parents=True, exist_ok=True)
            for name in ("000000.jpg", "000001.jpg"):
                Image.new("RGB", (4, 4), (20, 40, 60)).save(frames / name, format="JPEG")

        from pipeline.run import drive

        drive.reextract_ingest_frames = lambda workspace: restore()
        drive.validate(root, "ingest")
        self.assertTrue((frames / "000000.jpg").is_file())
        self.assertTrue((frames / "000001.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
