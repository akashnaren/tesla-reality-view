"""Path-escape and work-root guards. Temp dirs only."""

import os
import tempfile
import unittest
from pathlib import Path

from pipeline.storage.paths import (
    PathEscape,
    assert_inside_work_root,
    authorize_runs_root,
    contain_path,
    contain_run,
    exclusive_replace_bytes,
    is_protected,
    refuse_bot_box_root,
    run_dir,
    unlink_contained,
    validate_run_id,
)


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

    def test_non_default_work_root_requires_storage_test_flag(self):
        with self.assertRaises(PathEscape):
            authorize_runs_root(self.root, env={})
        self.assertEqual(
            authorize_runs_root(self.root, env={"RS_STORAGE_TEST": "1"}),
            self.root,
        )


if __name__ == "__main__":
    unittest.main()
