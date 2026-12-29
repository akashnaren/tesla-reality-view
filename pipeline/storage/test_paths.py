"""Path-escape and work-root guards. Temp dirs only."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipeline.run.safe_write import safe_copy
from pipeline.storage.paths import (
    PathEscape,
    assert_inside_work_root,
    authorize_runs_root,
    iter_mp4_for_fingerprint,
    contain_path,
    contain_run,
    exclusive_replace_bytes,
    is_protected,
    refuse_bot_box_root,
    run_dir,
    safe_append,
    safe_mkdir,
    safe_read_text,
    safe_write_text,
    unlink_contained,
    validate_run_id,
)

RUN_DIR = Path(__file__).resolve().parents[1] / "run"
if str(RUN_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_DIR))
from transactions import begin, lock  # noqa: E402


class PathGuards(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.root.mkdir()
        self.run = self.root / "demo"
        self.run.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_file_inside_root_is_allowed(self):
        target = self.run / "frame.png"
        target.write_bytes(b"png")
        self.assertEqual(assert_inside_work_root(target, self.run), Path(os.path.abspath(target)))

    def test_parent_escape_is_refused(self):
        outside = Path(self.tmp.name) / "outside.txt"
        outside.write_text("no")
        sneaky = self.run / ".." / ".." / "outside.txt"
        with self.assertRaises(PathEscape):
            assert_inside_work_root(sneaky, self.run)

    def test_symlink_to_outside_file_is_refused_unless_leaf_unlink(self):
        outside = Path(self.tmp.name) / "secret.mp4"
        outside.write_bytes(b"clip")
        link = self.run / "alias.mp4"
        link.symlink_to(outside)
        with self.assertRaises(PathEscape):
            contain_path(link, self.run)
        self.assertEqual(
            contain_path(link, self.run, allow_leaf_symlink=True),
            Path(os.path.abspath(link)),
        )
        self.assertTrue(outside.is_file())

    def test_symlink_directory_escape_is_refused_for_real_files(self):
        outside = Path(self.tmp.name) / "outside-dir"
        outside.mkdir()
        (outside / "x.bin").write_bytes(b"x")
        linked = self.run / "escape"
        linked.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(PathEscape):
            assert_inside_work_root(linked / "x.bin", self.run)

    def test_bot_box_root_is_refused(self):
        with self.assertRaises(PathEscape):
            refuse_bot_box_root("/workspace/renders")
        with self.assertRaises(PathEscape):
            refuse_bot_box_root("/home/box/runs")

    def test_user_dirs_are_protected(self):
        home = Path.home()
        self.assertTrue(is_protected(home / "Downloads" / "clip.mp4"))
        self.assertTrue(is_protected(home / "Desktop" / "clip.mp4"))
        self.assertTrue(is_protected(home / "Documents" / "clip.mp4"))

    def test_invalid_run_id_is_refused(self):
        with self.assertRaises(ValueError):
            run_dir("../etc", root=self.root)
        with self.assertRaises(ValueError):
            run_dir("a/b", root=self.root)
        with self.assertRaises(ValueError):
            validate_run_id("..")
        with self.assertRaises(ValueError):
            contain_run(self.root, "../victim")

    def test_absolute_outside_path_is_refused(self):
        with self.assertRaises(PathEscape):
            assert_inside_work_root("/etc/passwd", self.run)

    def test_symlinked_run_dir_is_refused(self):
        outside = Path(self.tmp.name) / "outside-workspace"
        outside.mkdir()
        linked = self.root / "linked"
        linked.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(PathEscape):
            contain_run(self.root, "linked")

    def test_exclusive_replace_does_not_write_through_hard_link(self):
        outside = Path(self.tmp.name) / "precious.bin"
        outside.write_bytes(b"precious-user-bytes")
        dest = self.run / "export.bin"
        os.link(outside, dest)
        exclusive_replace_bytes(dest, b"new-bytes", self.run)
        self.assertEqual(outside.read_bytes(), b"precious-user-bytes")
        self.assertEqual(dest.read_bytes(), b"new-bytes")
        self.assertEqual(dest.stat().st_nlink, 1)

    def test_unlink_contained_refuses_swapped_directory_symlink(self):
        frames = self.run / "frames"
        frames.mkdir()
        (frames / "0001.png").write_bytes(b"frame")
        outside = Path(self.tmp.name) / "outside-frames"
        outside.mkdir()
        victim = outside / "0001.png"
        victim.write_bytes(b"outside-frame")
        frames.rename(self.run / "frames-real")
        frames.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(PathEscape):
            unlink_contained(frames / "0001.png", self.run)
        self.assertEqual(victim.read_bytes(), b"outside-frame")

    def test_exclusive_replace_rename_stays_on_opened_directory(self):
        export = self.run / "export"
        export.mkdir()
        dest = export / "final.mp4"
        outside = Path(self.tmp.name) / "Downloads"
        outside.mkdir()
        real_rename = os.rename
        swapped = {"done": False}

        def swap_then_rename(src, dst, **kwargs):
            if not swapped["done"]:
                swapped["done"] = True
                real_rename(export, self.run / "export-real")
                export.symlink_to(outside, target_is_directory=True)
            return real_rename(src, dst, **kwargs)

        with mock.patch("os.rename", side_effect=swap_then_rename):
            exclusive_replace_bytes(dest, b"escaped-bytes", self.run)
        self.assertFalse((outside / "final.mp4").exists())
        self.assertEqual(
            (self.run / "export-real" / "final.mp4").read_bytes(),
            b"escaped-bytes",
        )

    def test_safe_write_refuses_symlink_and_hard_link_append(self):
        outside = Path(self.tmp.name) / "outside-log.txt"
        outside.write_text("keep-outside")
        link = self.run / "stage.log"
        link.symlink_to(outside)
        with self.assertRaises(PathEscape):
            safe_write_text(link, "overwritten-by-stage", self.run)
        self.assertEqual(outside.read_text(), "keep-outside")
        link.unlink()
        os.link(outside, link)
        with self.assertRaises(PathEscape):
            with safe_append(link, self.run) as handle:
                handle.write("append-through-hard-link")
        self.assertEqual(outside.read_text(), "keep-outside")

    def test_safe_mkdir_refuses_symlink_directory(self):
        outside = Path(self.tmp.name) / "outside-logs"
        outside.mkdir()
        (self.run / "logs").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(PathEscape):
            safe_mkdir(self.run / "logs", self.run)
        self.assertTrue((self.run / "logs").is_symlink())
        self.assertEqual(list(outside.iterdir()), [])

    def test_safe_read_refuses_symlink(self):
        outside = Path(self.tmp.name) / "stolen.json"
        outside.write_text('{"stolen": true}')
        link = self.run / "by-name.json"
        link.symlink_to(outside)
        with self.assertRaises(PathEscape):
            safe_read_text(link, self.run)

    def test_runner_lock_refuses_symlink_and_hard_link(self):
        outside = Path(self.tmp.name) / "outside-lock.txt"
        outside.write_text("keep-lock")
        lock_path = self.run / "runner.lock"
        os.link(outside, lock_path)
        with self.assertRaises(PathEscape):
            with lock(lock_path, False, {"pid": 1}, drive="demo"):
                pass
        self.assertEqual(outside.read_text(), "keep-lock")
        lock_path.unlink()
        lock_path.symlink_to(outside)
        with self.assertRaises(PathEscape):
            with lock(lock_path, False, {"pid": 1}, drive="demo"):
                pass
        self.assertEqual(outside.read_text(), "keep-lock")
        self.assertTrue(lock_path.is_symlink())

    def test_resume_allows_verified_begin_links_and_refuses_planted_ones(self):
        generations = self.run / ".generations"
        generations.mkdir()
        previous = generations / "prev"
        previous.mkdir()
        (previous / "inventory.json").write_text('{"version": 1}\n')
        (previous / "data" / "drive").mkdir(parents=True)
        (previous / "data" / "drive" / "meta.json").write_text('{"fps": 36}\n')
        pointer = self.run / "fingerprint"
        pointer.symlink_to(previous, target_is_directory=True)
        work = begin(pointer, "inventory", [])
        self.assertTrue((work / "inventory.json").is_symlink())
        self.assertTrue((work / "data").is_symlink())
        previous_rs = os.environ.get("RS")
        os.environ["RS"] = str(work)
        try:
            from pipeline.run.raw import write

            write(work / "inventory.json", {"version": 2})
            write(work / "data" / "drive" / "meta.json", {"fps": 30})
            safe_mkdir(work / "data" / "drive" / "frames" / "front", work)
        finally:
            if previous_rs is None:
                os.environ.pop("RS", None)
            else:
                os.environ["RS"] = previous_rs
        self.assertFalse((work / "inventory.json").is_symlink())
        self.assertEqual(json.loads((work / "inventory.json").read_text())["version"], 2)
        self.assertEqual(json.loads((previous / "inventory.json").read_text())["version"], 1)
        self.assertEqual(
            json.loads((work / "data" / "drive" / "meta.json").read_text())["fps"],
            30,
        )
        self.assertTrue((work / "data" / "drive" / "frames" / "front").is_dir())

        outside = Path(self.tmp.name) / "outside-inventory.json"
        outside.write_text('{"stolen": true}\n')
        planted = work / "inventory.json"
        planted.unlink()
        planted.symlink_to(outside)
        with self.assertRaises(PathEscape):
            safe_write_text(planted, '{"version": 3}\n', work)
        self.assertEqual(outside.read_text(), '{"stolen": true}\n')

        outside_data = Path(self.tmp.name) / "outside-data"
        outside_data.mkdir()
        (work / "data").unlink()
        (work / "data").symlink_to(outside_data, target_is_directory=True)
        with self.assertRaises(PathEscape):
            safe_write_text(work / "data" / "drive" / "meta.json", '{"fps": 1}\n', work)
        self.assertEqual(list(outside_data.iterdir()), [])

    def test_non_default_work_root_requires_storage_test_flag(self):
        with self.assertRaises(PathEscape):
            authorize_runs_root(self.root, env={})
        self.assertEqual(
            authorize_runs_root(self.root, env={"RS_STORAGE_TEST": "1"}),
            self.root,
        )

    def test_storage_test_refuses_root_and_home(self):
        with self.assertRaises(PathEscape):
            authorize_runs_root("/", env={"RS_STORAGE_TEST": "1"})
        with self.assertRaises(PathEscape):
            authorize_runs_root(str(Path.home()), env={"RS_STORAGE_TEST": "1"})

    def test_safe_copy_preserves_mode_and_mtime(self):
        src = Path(self.tmp.name) / "classify"
        src.write_bytes(b"#!/bin/sh\n")
        src.chmod(0o755)
        stamp = 1_700_000_000
        os.utime(src, (stamp, stamp))
        dest = self.run / "classify"
        safe_copy(src, dest)
        self.assertEqual(dest.stat().st_mode & 0o777, 0o755)
        self.assertEqual(int(dest.stat().st_mtime), stamp)

    def test_fingerprint_includes_symlinked_mp4(self):
        footage = Path(self.tmp.name) / "TeslaCam"
        footage.mkdir()
        inner = footage / "inner"
        inner.mkdir()
        (inner / "b.mp4").write_bytes(b"clip")
        (footage / "c.mp4").symlink_to(inner / "b.mp4")
        names = sorted(p.name for p in iter_mp4_for_fingerprint(footage))
        self.assertEqual(names, ["b.mp4", "c.mp4"])


if __name__ == "__main__":
    unittest.main()
