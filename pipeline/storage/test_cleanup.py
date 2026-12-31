"""Cleanup safety: dry-run, TTLs, path escapes, symlinks, partial failures."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))
from transactions import begin, initialize, lock, promote

from pipeline.storage.cleanup import (
    cleanup,
    load_rollout,
    prune_expired_failed_scratch,
    safe_delete,
    verified_rollout,
)
from pipeline.storage.drive_proof import verify_drive_proof
from pipeline.storage.export import export_final
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import (
    load_manifest,
    record_file,
    record_written,
    refresh_manifest,
    save_manifest,
)
from pipeline.storage.paths import PathEscape, safe_write_bytes
from pipeline.storage.workspace import mark_encoded, mark_failed, prepare_run
from pipeline.common.stage_hashes import (
    record_poses,
    record_rig_after,
    record_road,
    snapshot_alignment_inputs,
)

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
        refresh_manifest(self.run)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dry_run_default_does_not_delete(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        result = cleanup(runs_root=self.root, apply=False, fetcher=fetcher)
        self.assertTrue(self.frame.is_file())
        self.assertFalse(result["apply"])
        actions = result["runs"][0]["reported"]
        self.assertTrue(any(item["path"] == "frames/0001.png" for item in actions))

    def test_apply_deletes_scratch_after_clean_encode(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        result = cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        self.assertTrue(result["ok"])
        self.assertFalse(self.frame.exists())
        self.assertTrue(self.clip.is_file())
        self.assertTrue((self.run / "run-manifest.json").is_file())

    def test_failed_scratch_kept_until_24h(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        mark_failed(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(self.frame.is_file())
        old = time.time() - 25 * 3600
        os.utime(self.frame, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertTrue(self.frame.is_file())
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
        save_manifest(self.run, record_file(self.run, self.frame))
        outside = Path(self.tmp.name) / "outside.bin"
        outside.write_bytes(b"keep-me")
        link = self.run / "frames" / "escape.png"
        link.symlink_to(outside)
        save_manifest(self.run, record_file(self.run, link))
        refresh_manifest(self.run)
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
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
        save_manifest(self.run, record_file(self.run, self.frame))
        other = self.run / "frames" / "0002.png"
        other.write_bytes(b"frame2")
        save_manifest(self.run, record_file(self.run, other))
        mark_encoded(self.run)
        refresh_manifest(self.run)

        real_unlink = os.unlink

        def flaky(path, *args, **kwargs):
            if Path(path).name == "0001.png" or path == "0001.png":
                raise OSError("simulated unlink failure")
            return real_unlink(path, *args, **kwargs)

        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        with mock.patch("os.unlink", flaky):
            result = cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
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
        kept = result["runs"][0]["kept"]
        self.assertTrue(any(item["kind"] == "final" for item in kept))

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

    def _prove(self):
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
        return local

    def test_c1_run_id_dotdot_does_not_delete_outside(self):
        victim = Path(self.tmp.name) / "victim"
        victim.mkdir()
        keep = victim / "keep-me.bin"
        keep.write_bytes(b"keep-me")
        frame = victim / "frames"
        frame.mkdir()
        (frame / "0001.png").write_bytes(b"frame")
        (victim / "run-manifest.json").write_text(
            '{"run_id":"victim","status":"encoded","source_clips":[],'
            '"files":[{"path":"frames/0001.png","kind":"frame","bytes":5,'
            '"mtime":0},{"path":"keep-me.bin","kind":"intermediate","bytes":7,'
            '"mtime":0}]}\n'
        )
        with self.assertRaises(ValueError):
            cleanup(runs_root=self.root, run_id="../victim", apply=True)
        self.assertTrue(keep.is_file())
        self.assertTrue((frame / "0001.png").is_file())

    def test_c2_published_releases_are_never_deleted(self):
        release = self.run / "releases" / "preview-1"
        (release / "ground").mkdir(parents=True)
        (release / "rsb").mkdir()
        (release / "objects").mkdir()
        files = {
            release / "map.json": b"{}",
            release / "ground" / "tile.webp": b"webp",
            release / "rsb" / "index.json": b"{}",
            release / "objects" / "1.ply": b"ply",
        }
        for path, data in files.items():
            path.write_bytes(data)
        scene = Path(self.tmp.name) / "scene-link"
        scene.symlink_to(release, target_is_directory=True)
        refresh_manifest(self.run)
        self._prove()
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        for path in files:
            self.assertTrue(path.is_file(), path)
        mark_failed(self.run)
        old = time.time() - 25 * 3600
        for path in files:
            os.utime(path, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        for path in files:
            self.assertTrue(path.is_file(), path)

    def test_c2_live_generation_symlink_keeps_target_frames(self):
        gen = self.run / ".generations" / "abc" / "frames"
        gen.mkdir(parents=True)
        frame = gen / "0001.png"
        frame.write_bytes(b"gen-frame")
        (self.run / "current").symlink_to(self.run / ".generations" / "abc")
        refresh_manifest(self.run)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(frame.is_file())

    def test_h1_cleanup_refuses_symlink_run_dir(self):
        outside = Path(self.tmp.name) / "outside-workspace"
        (outside / "frames").mkdir(parents=True)
        victim = outside / "frames" / "0001.png"
        victim.write_bytes(b"outside-frame")
        (outside / "run-manifest.json").write_text(
            '{"run_id":"linked","status":"encoded","source_clips":[],'
            '"files":[{"path":"frames/0001.png","kind":"frame","bytes":13,'
            '"mtime":0}]}\n'
        )
        linked = self.root / "linked"
        linked.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(PathEscape):
            cleanup(runs_root=self.root, run_id="linked", apply=True)
        self.assertTrue(victim.is_file())

    def test_h4_tampered_or_forged_proof_does_not_delete_final(self):
        local = self._prove()
        local.write_bytes(b"TAMPERED-AFTER-PROOF")
        from pipeline.storage.config import load_config

        cfg = load_config()
        cfg = dict(cfg)
        cfg["final_video_delete_mode"] = "auto"
        rollout = self.root.parent / "cleanup-rollout.json"
        rollout.write_text('{"checksum_gate_passes": 2, "runs": ["a", "b"]}\n')
        cleanup(runs_root=self.root, apply=True, config=cfg)
        self.assertTrue(local.is_file())
        self.assertEqual(local.read_bytes(), b"TAMPERED-AFTER-PROOF")
        manifest = load_manifest(self.run)
        manifest["drive_proof"] = {"forged": True}
        save_manifest(self.run, manifest)
        local.write_bytes(b"final-render-bytes")
        cleanup(runs_root=self.root, apply=True, config=cfg)
        self.assertTrue(local.is_file())

    def test_m1_synthetic_proves_do_not_advance_rollout(self):
        self._prove()
        other = prepare_run(
            "demo2",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )["path"]
        final = Path(self.tmp.name) / "final2.mp4"
        final.write_bytes(b"final-render-bytes-2")
        export_final(other, final)
        local = other / "export" / "final2.mp4"
        hashes = file_hashes(local)
        verify_drive_proof(
            other,
            {
                "id": "drive-file-2",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
        )
        state = load_rollout(self.root)
        self.assertEqual(state["checksum_gate_passes"], 0)
        self.assertEqual(verified_rollout(self.root)["checksum_gate_passes"], 0)

    def test_m4_runner_lock_keeps_scratch_even_if_encoded(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        with lock(self.run / "runner.lock", False, {"pid": os.getpid()}, drive="demo"):
            cleanup(runs_root=self.root, apply=True)
            self.assertTrue(self.frame.is_file())

    def test_m5_cleanup_refuses_override_without_test_flag(self):
        os.environ.pop("RS_STORAGE_TEST", None)
        with self.assertRaises(PathEscape):
            cleanup(runs_root=self.root, apply=True)
        self.assertTrue(self.frame.is_file())

    def test_m6_render_mp4_kept_without_drive_proof(self):
        render = self.run / "out" / "render.mp4"
        render.parent.mkdir()
        render.write_bytes(b"render-bytes")
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(render.is_file())

    def test_r2_only_mark_does_not_let_cleanup_delete_scratch(self):
        mark_encoded(self.run, only="inventory")
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(self.frame.is_file())
        self.assertEqual(load_manifest(self.run)["status"], "running")

    def test_r3_hand_written_rollout_file_does_not_arm_auto_delete(self):
        mark_encoded(self.run)
        local = self._prove()
        from pipeline.storage.config import load_config

        cfg = dict(load_config())
        cfg["final_video_delete_mode"] = "auto"
        rollout = self.root.parent / "cleanup-rollout.json"
        rollout.write_text('{"checksum_gate_passes": 2, "runs": ["a", "b"]}\n')
        cleanup(runs_root=self.root, apply=True, config=cfg)
        self.assertTrue(local.is_file())
        self.assertEqual(verified_rollout(self.root, config=cfg)["checksum_gate_passes"], 0)

    def test_r4_safe_delete_refuses_swapped_directory_symlink(self):
        outside = Path(self.tmp.name) / "outside-frames"
        outside.mkdir()
        victim = outside / "0001.png"
        victim.write_bytes(b"outside-frame")
        frames = self.run / "frames"
        frames.rename(self.run / "frames-real")
        frames.symlink_to(outside, target_is_directory=True)
        manifest = load_manifest(self.run)
        with self.assertRaises(Exception):
            safe_delete(frames / "0001.png", self.run, manifest)
        self.assertEqual(victim.read_bytes(), b"outside-frame")

    def _write_retained(self, prefix=""):
        base = self.run / prefix if prefix else self.run
        hashes = base / "work" / "run" / "stage-hashes"
        align = base / "work" / "run" / "align-inputs" / "first-atlas"
        hashes.mkdir(parents=True)
        align.mkdir(parents=True)
        pose = hashes / "poses.json"
        road = hashes / "road.json"
        atlas_hash = hashes / "atlas.json"
        frames = base / "work" / "run" / "align-inputs" / "frames.json"
        tile = align / "tile.png"
        for path, data in (
            (pose, b'{"poses":1}\n'),
            (road, b'{"road":1}\n'),
            (atlas_hash, b'{"atlas":1}\n'),
            (frames, b"[]\n"),
            (tile, b"atlas-tile"),
        ):
            path.write_bytes(data)
            save_manifest(self.run, record_file(self.run, path))
        return pose, road, atlas_hash, frames, tile

    def test_stage_hashes_and_align_inputs_survive_clean_encode(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        from pipeline.storage.config import load_config
        from pipeline.storage.manifest import classify_kind

        cfg = load_config()
        self.assertEqual(cfg["ttl_stage_hashes_days"], 30)
        self.assertEqual(cfg["ttl_align_inputs_hours"], 72)
        self.assertEqual(classify_kind("work/run/stage-hashes/poses.json"), "stage_hash")
        self.assertEqual(
            classify_kind("work/run/align-inputs/first-atlas/tile.png"), "align_input"
        )
        pose, road, atlas_hash, frames, tile = self._write_retained()
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        self.assertFalse(self.frame.exists())
        for path in (pose, road, atlas_hash, frames, tile):
            self.assertTrue(path.is_file(), path)
        self.assertTrue(self.clip.is_file())

    def test_align_inputs_kept_72h_then_deleted_hashes_kept_30_days(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        pose, road, atlas_hash, frames, tile = self._write_retained()
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time(), fetcher=fetcher)
        self.assertTrue(tile.is_file())
        old = time.time() - 73 * 3600
        for path in (frames, tile):
            os.utime(path, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time(), fetcher=fetcher)
        self.assertFalse(frames.exists())
        self.assertFalse(tile.exists())
        self.assertTrue(pose.is_file())
        aged = time.time() - 31 * 24 * 3600
        for path in (pose, road, atlas_hash):
            os.utime(path, (aged, aged))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time(), fetcher=fetcher)
        self.assertFalse(pose.exists())
        self.assertFalse(road.exists())
        self.assertFalse(atlas_hash.exists())
        self.assertTrue((self.run / "run-manifest.json").is_file())

    def test_failed_run_keeps_align_inputs_past_scratch_ttl(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        pose, _road, _atlas, frames, tile = self._write_retained()
        mark_failed(self.run)
        old = time.time() - 25 * 3600
        os.utime(self.frame, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertTrue(self.frame.is_file())
        self.assertTrue(pose.is_file())
        self.assertTrue(frames.is_file())
        self.assertTrue(tile.is_file())

    def test_generation_stage_hashes_and_align_inputs_use_retained_ttls(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        prefix = ".generations/fp-atlas"
        pose, _road, _atlas, frames, tile = self._write_retained(prefix)
        other = self.run / prefix / "work" / "run" / "atlas" / "tile.png"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"live-atlas")
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        self.assertTrue(pose.is_file())
        self.assertTrue(frames.is_file())
        self.assertTrue(tile.is_file())
        self.assertTrue(other.is_file())
        old = time.time() - 73 * 3600
        os.utime(frames, (old, old))
        os.utime(tile, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time(), fetcher=fetcher)
        self.assertFalse(frames.exists())
        self.assertFalse(tile.exists())
        self.assertTrue(pose.is_file())
        self.assertTrue(other.is_file())

    def test_warn_prune_keeps_fresh_hashes_and_align_inputs(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        pose, _road, _atlas, frames, tile = self._write_retained()
        mark_failed(self.run)
        old = time.time() - 25 * 3600
        os.utime(self.frame, (old, old))
        refresh_manifest(self.run)
        prune_expired_failed_scratch(self.root, apply=True, now=time.time())
        self.assertTrue(self.frame.is_file())
        self.assertTrue(pose.is_file())
        self.assertTrue(frames.is_file())
        self.assertTrue(tile.is_file())

    def test_l1_hard_link_of_source_clip_is_kept(self):
        linked = self.run / "work.bin"
        os.link(self.clip, linked)
        manifest = load_manifest(self.run)
        manifest["source_clips"] = [str(self.clip)]
        save_manifest(self.run, manifest)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertTrue(linked.is_file())
        self.assertTrue(self.clip.is_file())

    def test_apply_leaves_unknown_secret_manifest_and_backups(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        kept = {
            "notes.txt": b"unknown-notes",
            ".env": b"secret-env",
            "credentials.json": b'{"synthetic":"not a real secret"}',
            "token.json": b'{"synthetic":"not a real token"}',
            "private.pem": b"synthetic-pem",
            "manifest-123456789abc.json": b"{}\n",
        }
        for name, data in kept.items():
            (self.run / name).write_bytes(data)
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        for name, data in kept.items():
            path = self.run / name
            self.assertTrue(path.is_file(), name)
            self.assertEqual(path.read_bytes(), data, name)
        self.assertTrue((self.run / "run-manifest.json").is_file())
        self.assertFalse(self.frame.exists())

    def test_unknown_secret_and_manifest_backup_are_kept(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        for name in (".env", "credentials.json", "token.json", "notes.txt", "manifest-abc.json"):
            (self.run / name).write_bytes(b"keep")
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        for name in (".env", "credentials.json", "token.json", "notes.txt", "manifest-abc.json"):
            self.assertTrue((self.run / name).is_file(), name)
        self.assertFalse(self.frame.exists())

    def test_released_lock_does_not_block_cleanup(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        with lock(self.run / "runner.lock", False, {"pid": os.getpid()}, drive="demo"):
            pass
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time() + 31 * 86400, fetcher=fetcher)
        self.assertTrue((self.run / "run-manifest.json").is_file())
        self.assertFalse(self.frame.exists())

    def test_replaced_file_is_not_deleted(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        self.frame.unlink()
        self.frame.write_bytes(b"user replacement")
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(self.frame.read_bytes(), b"user replacement")

    def _replace_recorded_frame(self):
        frame = self.run / "frames" / "frame.png"
        frame.write_bytes(b"generated")
        mark_encoded(self.run)
        refresh_manifest(self.run)
        frame.unlink()
        frame.write_bytes(b"user replacement")
        return frame

    def test_second_cleanup_keeps_a_replaced_frame(self):
        frame = self._replace_recorded_frame()
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(frame.read_bytes(), b"user replacement")
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(frame.read_bytes(), b"user replacement")

    def test_drive_refresh_then_cleanup_keeps_a_replaced_frame(self):
        frame = self._replace_recorded_frame()
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(frame.read_bytes(), b"user replacement")
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(frame.read_bytes(), b"user replacement")

    def test_files_added_under_frames_after_encode_survive_cleanup(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        notes = self.run / "frames" / "notes.txt"
        key = self.run / "frames" / "id_rsa"
        notes.write_bytes(b"late notes")
        key.write_bytes(b"synthetic-key")
        refresh_manifest(self.run)
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True)
            self.assertEqual(notes.read_bytes(), b"late notes")
            self.assertEqual(key.read_bytes(), b"synthetic-key")

    def _survive_apply(self, path, payload):
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True)
            self.assertEqual(path.read_bytes(), payload)

    def test_file_written_while_running_survives_cleanup(self):
        save_manifest(self.run, record_file(self.run, self.frame))
        notes = self.run / "frames" / "notes.txt"
        photo = self.run / "frames" / "user.png"
        notes.write_bytes(b"late notes")
        photo.write_bytes(b"user photo")
        refresh_manifest(self.run)
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
            self.assertEqual(notes.read_bytes(), b"late notes")
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
            self.assertEqual(photo.read_bytes(), b"user photo")
        self.assertFalse(self.frame.exists())

    def test_file_written_after_encode_before_refresh_survives_cleanup(self):
        mark_encoded(self.run)
        notes = self.run / "frames" / "notes.txt"
        key = self.run / "frames" / "id_rsa"
        notes.write_bytes(b"late notes")
        key.write_bytes(b"synthetic-key")
        refresh_manifest(self.run)
        self._survive_apply(notes, b"late notes")
        self._survive_apply(key, b"synthetic-key")

    def test_cleanup_before_sealing_refresh_keeps_a_later_notes_file(self):
        mark_encoded(self.run)
        notes = self.run / "frames" / "notes.txt"
        notes.write_bytes(b"late notes")
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(notes.read_bytes(), b"late notes")
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(notes.read_bytes(), b"late notes")

    def test_resume_does_not_adopt_a_file_added_while_running_was_stuck(self):
        notes = self.run / "frames" / "notes.txt"
        notes.write_bytes(b"late notes")
        prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        mark_encoded(self.run)
        refresh_manifest(self.run)
        self._survive_apply(notes, b"late notes")

    def test_failed_refresh_does_not_adopt_a_notes_file(self):
        notes = self.run / "frames" / "notes.txt"
        notes.write_bytes(b"late notes")
        mark_failed(self.run)
        refresh_manifest(self.run)
        old = time.time() - 25 * 3600
        os.utime(notes, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertEqual(notes.read_bytes(), b"late notes")

    def test_file_written_after_resume_survives_cleanup(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )
        notes = self.run / "frames" / "after-resume.txt"
        notes.write_bytes(b"after resume")
        refresh_manifest(self.run)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        self._survive_apply(notes, b"after resume")

    def test_unrecorded_generation_hash_survives_aged_cleanup(self):
        planted = (
            self.run / ".generations" / "fp" / "work" / "run" / "stage-hashes" / "atlas.json"
        )
        planted.parent.mkdir(parents=True)
        planted.write_bytes(b"user hash")
        refresh_manifest(self.run)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        old = time.time() - 31 * 24 * 3600
        os.utime(planted, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertEqual(planted.read_bytes(), b"user hash")

    def test_writer_record_lets_cleanup_delete_only_recorded_scratch(self):
        written = self.run / "frames" / "written.png"
        safe_write_bytes(written, b"pipeline-frame", self.run)
        declared = self.run / "frames" / "declared.png"
        declared.write_bytes(b"declared-frame")
        notes = self.run / "frames" / "notes.txt"
        notes.write_bytes(b"late notes")
        mark_encoded(self.run)
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {"id": "drive-file-1", "size": hashes["size"], "md5Checksum": hashes["md5"]}

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        self.assertFalse(written.exists())
        self.assertEqual(declared.read_bytes(), b"declared-frame")
        self.assertEqual(notes.read_bytes(), b"late notes")
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["frames/notes.txt"], "unknown")
        self.assertEqual(origins["frames/declared.png"], "unknown")

    def test_copied_user_align_input_and_stage_hash_stay_unknown(self):
        source = self.run / "live"
        work = self.run / ".generations" / "atlas-next"
        align = source / "work" / "run" / "align-inputs" / "user-align.txt"
        atlas = source / "work" / "run" / "stage-hashes" / "atlas.json"
        align.parent.mkdir(parents=True)
        atlas.parent.mkdir(parents=True)
        align.write_bytes(b"user align")
        atlas.write_bytes(b"user atlas")
        copied_align = work / "work" / "run" / "align-inputs" / "user-align.txt"
        copied_atlas = work / "work" / "run" / "stage-hashes" / "atlas.json"
        copied_align.parent.mkdir(parents=True)
        copied_atlas.parent.mkdir(parents=True)
        copied_align.write_bytes(align.read_bytes())
        copied_atlas.write_bytes(atlas.read_bytes())
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(
            origins[".generations/atlas-next/work/run/align-inputs/user-align.txt"],
            "unknown",
        )
        self.assertEqual(
            origins[".generations/atlas-next/work/run/stage-hashes/atlas.json"],
            "unknown",
        )
        mark_encoded(self.run)
        refresh_manifest(self.run)
        old = time.time() - 31 * 24 * 3600
        os.utime(copied_align, (old, old))
        os.utime(copied_atlas, (old, old))
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertEqual(copied_align.read_bytes(), b"user align")
        self.assertEqual(copied_atlas.read_bytes(), b"user atlas")

    def test_declared_directory_does_not_adopt_a_preexisting_file(self):
        atlas = self.run / "work" / "run" / "atlas"
        atlas.mkdir(parents=True)
        notes = atlas / "notes.txt"
        notes.write_bytes(b"user notes")
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertNotEqual(origins.get("work/run/atlas/notes.txt"), "pipeline")
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(notes.read_bytes(), b"user notes")

    def test_failed_stage_does_not_record_an_untouched_copy(self):
        source = self.run / "live"
        work = self.run / ".generations" / "atlas-failed"
        owned = source / "work" / "run" / "stage-hashes" / "atlas.json"
        owned.parent.mkdir(parents=True)
        owned.write_bytes(b"pipeline atlas")
        save_manifest(self.run, record_file(self.run, owned))
        copied = work / "work" / "run" / "stage-hashes" / "atlas.json"
        copied.parent.mkdir(parents=True)
        copied.write_bytes(owned.read_bytes())
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertNotEqual(
            origins.get(".generations/atlas-failed/work/run/stage-hashes/atlas.json"),
            "pipeline",
        )
        self.assertEqual(copied.read_bytes(), b"pipeline atlas")

    def test_successful_copy_does_not_adopt_an_unrecorded_copy(self):
        source = self.run / "live"
        work = self.run / ".generations" / "atlas-owned"
        owned = source / "frames" / "owned.png"
        owned.parent.mkdir(parents=True)
        owned.write_bytes(b"pipeline-frame")
        save_manifest(self.run, record_file(self.run, owned))
        copied = work / "frames" / "owned.png"
        copied.parent.mkdir(parents=True)
        copied.write_bytes(owned.read_bytes())
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["live/frames/owned.png"], "pipeline")
        self.assertEqual(origins[".generations/atlas-owned/frames/owned.png"], "unknown")
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(copied.read_bytes(), b"pipeline-frame")

    def test_files_created_under_declared_paths_during_stage_survive_cleanup(self):
        align = (
            self.run
            / ".generations"
            / "atlas-live"
            / "work"
            / "run"
            / "align-inputs"
            / "notes.txt"
        )
        atlas = (
            self.run
            / ".generations"
            / "atlas-live"
            / "work"
            / "run"
            / "stage-hashes"
            / "atlas.json"
        )
        declared_dir = self.run / "work" / "run" / "atlas" / "notes.txt"
        align.parent.mkdir(parents=True)
        atlas.parent.mkdir(parents=True)
        declared_dir.parent.mkdir(parents=True)
        align.write_bytes(b"stage notes")
        atlas.write_bytes(b"user atlas")
        declared_dir.write_bytes(b"atlas notes")
        refresh_manifest(self.run)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        old = time.time() - 31 * 24 * 3600
        os.utime(align, (old, old))
        os.utime(atlas, (old, old))
        os.utime(declared_dir, (old, old))
        refresh_manifest(self.run)
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True, now=time.time())
            self.assertEqual(align.read_bytes(), b"stage notes")
            self.assertEqual(atlas.read_bytes(), b"user atlas")
            self.assertEqual(declared_dir.read_bytes(), b"atlas notes")
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(
            origins[".generations/atlas-live/work/run/align-inputs/notes.txt"],
            "unknown",
        )
        self.assertEqual(
            origins[".generations/atlas-live/work/run/stage-hashes/atlas.json"],
            "unknown",
        )

    def test_failed_or_preexisting_frame_write_is_not_recorded(self):
        frames = self.run / "data" / "drive" / "frames" / "front"
        frames.mkdir(parents=True)
        preexisting = frames / "000001.jpg"
        preexisting.write_bytes(b"user-frame")
        failed = frames / "000002.jpg"
        from pipeline.ingest.ingest import record_created_frame

        record_created_frame(preexisting, existed_before=True, wrote=True)
        record_created_frame(failed, existed_before=False, wrote=False)
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["data/drive/frames/front/000001.jpg"], "unknown")
        self.assertNotIn("data/drive/frames/front/000002.jpg", origins)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(preexisting.read_bytes(), b"user-frame")

    def test_unrecorded_frame_path_is_not_overwritten(self):
        frames = self.run / "data" / "drive" / "frames" / "front"
        frames.mkdir(parents=True)
        preexisting = frames / "000001.jpg"
        preexisting.write_bytes(b"user-frame")
        recorded = frames / "000002.jpg"
        recorded.write_bytes(b"pipeline-frame")
        record_written(recorded)
        from pipeline.ingest.ingest import finish_frame_write, prepare_frame_write

        with self.assertRaises(FileExistsError):
            prepare_frame_write(preexisting)
        self.assertEqual(preexisting.read_bytes(), b"user-frame")
        prepare_frame_write(recorded)
        recorded.write_bytes(b"rewritten-frame")
        finish_frame_write(recorded, True)
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["data/drive/frames/front/000001.jpg"], "unknown")
        self.assertEqual(origins["data/drive/frames/front/000002.jpg"], "pipeline")
        self.assertEqual(recorded.read_bytes(), b"rewritten-frame")
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(preexisting.read_bytes(), b"user-frame")

    def test_alignment_snapshot_skips_and_keeps_stray_files(self):
        atlas = self.run / "work" / "run" / "atlas" / "tiles"
        atlas.mkdir(parents=True)
        owned = atlas / "0_0.png"
        stray = atlas / "notes.txt"
        owned.write_bytes(b"tile")
        stray.write_bytes(b"stray atlas")
        record_written(owned)
        kept = self.run / "work" / "run" / "align-inputs" / "notes.txt"
        kept.parent.mkdir(parents=True)
        kept.write_bytes(b"stray align")
        (self.run / "work" / "run" / "atlas-state").mkdir(parents=True)
        (self.run / "calib").mkdir()
        (self.run / "work" / "run" / "atlas-state" / "observations.json").write_bytes(b"[]\n")
        (self.run / "calib" / "rig.json").write_bytes(b'{"cameras":{}}\n')
        cwd = Path.cwd()
        try:
            os.chdir(self.run)
            from pipeline.common.stage_hashes import snapshot_alignment_inputs

            snapshot_alignment_inputs()
        finally:
            os.chdir(cwd)
        copied = self.run / "work" / "run" / "align-inputs" / "first-atlas" / "tiles" / "0_0.png"
        skipped = self.run / "work" / "run" / "align-inputs" / "first-atlas" / "tiles" / "notes.txt"
        self.assertEqual(kept.read_bytes(), b"stray align")
        self.assertEqual(copied.read_bytes(), b"tile")
        self.assertFalse(skipped.exists())
        self.assertEqual(stray.read_bytes(), b"stray atlas")
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["work/run/align-inputs/notes.txt"], "unknown")
        self.assertEqual(
            origins["work/run/align-inputs/first-atlas/tiles/0_0.png"], "pipeline"
        )
        mark_encoded(self.run)
        refresh_manifest(self.run)
        old = time.time() - 31 * 24 * 3600
        os.utime(kept, (old, old))
        refresh_manifest(self.run)
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True, now=time.time())
            self.assertEqual(kept.read_bytes(), b"stray align")

    def test_unrecorded_stage_hash_is_not_merged_or_overwritten(self):
        hashes = self.run / "work" / "run" / "stage-hashes"
        hashes.mkdir(parents=True)
        planted = hashes / "atlas.json"
        planted.write_text('{"user": true}\n')
        poses = hashes / "poses.json"
        poses.write_text('{"user": "poses"}\n')
        road = hashes / "road.json"
        road.write_text('{"user": "road"}\n')
        owned = hashes / "owned.json"
        owned.write_text('{"kept": true}\n')
        record_written(owned)
        cwd = Path.cwd()
        try:
            os.chdir(self.run)
            from pipeline.common.stage_hashes import write_hashes

            with self.assertRaises(FileExistsError):
                write_hashes("atlas", {"first_atlas": "nope"})
            with self.assertRaises(FileExistsError):
                write_hashes("poses", {"cross_tracks": "nope"})
            with self.assertRaises(FileExistsError):
                write_hashes("road", {"road_trajectory": "nope"})
            self.assertEqual(planted.read_text(), '{"user": true}\n')
            self.assertEqual(poses.read_text(), '{"user": "poses"}\n')
            self.assertEqual(road.read_text(), '{"user": "road"}\n')
            doc = write_hashes("owned", {"rig_after": "abc"})
        finally:
            os.chdir(cwd)
        self.assertEqual(doc["kept"], True)
        self.assertEqual(doc["rig_after"], "abc")
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["work/run/stage-hashes/atlas.json"], "unknown")
        self.assertEqual(origins["work/run/stage-hashes/poses.json"], "unknown")
        self.assertEqual(origins["work/run/stage-hashes/road.json"], "unknown")
        self.assertEqual(origins["work/run/stage-hashes/owned.json"], "pipeline")
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(planted.read_text(), '{"user": true}\n')
        self.assertEqual(poses.read_text(), '{"user": "poses"}\n')
        self.assertEqual(road.read_text(), '{"user": "road"}\n')

    def test_unrecorded_align_input_name_is_not_overwritten(self):
        atlas = self.run / "work" / "run" / "atlas" / "tiles"
        atlas.mkdir(parents=True)
        owned = atlas / "0_0.png"
        owned.write_bytes(b"tile")
        record_written(owned)
        (self.run / "work" / "run" / "atlas-state").mkdir(parents=True)
        (self.run / "calib").mkdir()
        observations = self.run / "work" / "run" / "atlas-state" / "observations.json"
        observations.write_bytes(b"[]\n")
        record_written(observations)
        rig = self.run / "calib" / "rig.json"
        rig.write_bytes(b'{"cameras":{}}\n')
        record_written(rig)
        dest = self.run / "work" / "run" / "align-inputs"
        dest.mkdir(parents=True)
        planted = dest / "observations.json"
        planted.write_bytes(b"user-observations")
        frames = dest / "frames.json"
        frames.write_bytes(b"user-frames")
        cwd = Path.cwd()
        try:
            os.chdir(self.run)
            from pipeline.common.stage_hashes import snapshot_alignment_inputs

            with self.assertRaises(FileExistsError):
                snapshot_alignment_inputs()
        finally:
            os.chdir(cwd)
        self.assertEqual(planted.read_bytes(), b"user-observations")
        self.assertEqual(frames.read_bytes(), b"user-frames")
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(origins["work/run/align-inputs/observations.json"], "unknown")
        self.assertEqual(origins["work/run/align-inputs/frames.json"], "unknown")

    def test_unverified_proof_does_not_delete_final(self):
        local = self._prove()
        from pipeline.storage.config import load_config

        cfg = dict(load_config())
        cfg["final_video_delete_mode"] = "auto"
        cleanup(runs_root=self.root, apply=True, config=cfg)
        self.assertTrue(local.is_file())

    def _stage_generation(self, fingerprint, stage, exclusions):
        work = begin(fingerprint, stage, exclusions)
        return work

    def test_rerun_of_poses_road_and_atlas_rewrites_inherited_copies(self):
        fingerprint = self.run / "0123456789abcdef"
        initialize(fingerprint)
        cwd = Path.cwd()
        try:
            poses = self._stage_generation(
                fingerprint, "poses", ["work/poses", "poses"]
            )
            os.chdir(poses)
            record_poses()
            promote(fingerprint, poses)

            road = self._stage_generation(
                fingerprint,
                "road",
                ["work/road", "maps/ground-work", "poses/ego.npz", "poses/ego_causal.npz"],
            )
            os.chdir(road)
            record_road()
            promote(fingerprint, road)

            atlas = self._stage_generation(
                fingerprint,
                "atlas",
                [
                    "work/run/atlas",
                    "work/run/atlas-state",
                    "work/run/atlas-report",
                    "work/stitch-v2",
                ],
            )
            (atlas / "work/run/atlas/tiles").mkdir(parents=True)
            (atlas / "work/run/atlas/tiles/0_0.png").write_bytes(b"tile")
            (atlas / "work/run/atlas-state").mkdir(parents=True)
            (atlas / "work/run/atlas-state/observations.json").write_text("[]\n")
            (atlas / "calib").mkdir()
            (atlas / "calib/rig.json").write_text('{"cameras":{}}\n')
            record_written(atlas / "work/run/atlas/tiles/0_0.png")
            record_written(atlas / "work/run/atlas-state/observations.json")
            record_written(atlas / "calib/rig.json")
            os.chdir(atlas)
            snapshot_alignment_inputs()
            record_rig_after()
            promote(fingerprint, atlas)

            poses_rerun = self._stage_generation(
                fingerprint, "poses", ["work/poses", "poses"]
            )
            copied_poses = poses_rerun / "work/run/stage-hashes/poses.json"
            self.assertTrue(copied_poses.is_file())
            os.chdir(poses_rerun)
            record_poses()
            promote(fingerprint, poses_rerun)

            road_rerun = self._stage_generation(
                fingerprint,
                "road",
                ["work/road", "maps/ground-work", "poses/ego.npz", "poses/ego_causal.npz"],
            )
            os.chdir(road_rerun)
            record_road()
            promote(fingerprint, road_rerun)

            atlas_rerun = self._stage_generation(
                fingerprint,
                "atlas",
                [
                    "work/run/atlas",
                    "work/run/atlas-state",
                    "work/run/atlas-report",
                    "work/stitch-v2",
                ],
            )
            copied_atlas = atlas_rerun / "work/run/stage-hashes/atlas.json"
            copied_frames = atlas_rerun / "work/run/align-inputs/frames.json"
            self.assertTrue(copied_atlas.is_file())
            self.assertTrue(copied_frames.is_file())
            (atlas_rerun / "work/run/atlas/tiles").mkdir(parents=True)
            (atlas_rerun / "work/run/atlas/tiles/0_0.png").write_bytes(b"tile")
            (atlas_rerun / "work/run/atlas-state").mkdir(parents=True)
            (atlas_rerun / "work/run/atlas-state/observations.json").write_text("[]\n")
            record_written(atlas_rerun / "work/run/atlas/tiles/0_0.png")
            record_written(atlas_rerun / "work/run/atlas-state/observations.json")
            os.chdir(atlas_rerun)
            snapshot_alignment_inputs()
            record_rig_after()
            self.assertTrue(copied_atlas.is_file())
            self.assertIn("rig_after", copied_atlas.read_text())
        finally:
            os.chdir(cwd)

    def test_rerun_keeps_a_user_file_copied_onto_a_stage_hash_path(self):
        fingerprint = self.run / "0123456789abcdef"
        initialize(fingerprint)
        atlas = begin(
            fingerprint,
            "atlas",
            [
                "work/run/atlas",
                "work/run/atlas-state",
                "work/run/atlas-report",
                "work/stitch-v2",
            ],
        )
        planted = atlas / "work/run/stage-hashes/atlas.json"
        planted.parent.mkdir(parents=True)
        planted.write_text('{"user": true}\n')
        refresh_manifest(self.run)
        promote(fingerprint, atlas)
        rerun = begin(
            fingerprint,
            "atlas",
            [
                "work/run/atlas",
                "work/run/atlas-state",
                "work/run/atlas-report",
                "work/stitch-v2",
            ],
        )
        copied = rerun / "work/run/stage-hashes/atlas.json"
        (rerun / "work/run/atlas").mkdir(parents=True)
        (rerun / "work/run/atlas-state").mkdir(parents=True)
        (rerun / "calib").mkdir()
        (rerun / "calib/rig.json").write_text('{"cameras":{}}\n')
        cwd = Path.cwd()
        try:
            os.chdir(rerun)
            with self.assertRaises(FileExistsError):
                snapshot_alignment_inputs()
        finally:
            os.chdir(cwd)
        self.assertEqual(copied.read_text(), '{"user": true}\n')
        refresh_manifest(self.run)
        manifest = load_manifest(self.run)
        origins = {entry["path"]: entry.get("origin") for entry in manifest["files"]}
        self.assertEqual(
            origins[str(copied.relative_to(self.run))],
            "unknown",
        )

    def test_disk_pressure_prune_call_is_dry_run(self):
        source = Path(__file__).resolve().parents[1] / "run" / "drive.py"
        text = source.read_text()
        self.assertIn("prune_expired_failed_scratch(prepared[\"runs_root\"], apply=False)", text)
        self.assertNotIn("prune_expired_failed_scratch(prepared[\"runs_root\"], apply=True)", text)


if __name__ == "__main__":
    unittest.main()
