"""Path-escape and work-root guards. Temp dirs only."""

import tempfile
import unittest
from pathlib import Path

from pipeline.storage.paths import (
    PathEscape,
    assert_inside_work_root,
    is_protected,
    refuse_bot_box_root,
    run_dir,
)


class PathGuards(unittest.TestCase):
    def setUp(self):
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
        self.assertEqual(assert_inside_work_root(target, self.run), target.resolve())

    def test_parent_escape_is_refused(self):
        outside = Path(self.tmp.name) / "outside.txt"
        outside.write_text("no")
        sneaky = self.run / ".." / ".." / "outside.txt"
        with self.assertRaises(PathEscape):
            assert_inside_work_root(sneaky, self.run)

    def test_symlink_to_outside_file_is_a_link_inside_root(self):
        outside = Path(self.tmp.name) / "secret.mp4"
        outside.write_bytes(b"clip")
        link = self.run / "alias.mp4"
        link.symlink_to(outside)
        # The link inode lives in the run dir; containment of the link succeeds.
        self.assertEqual(assert_inside_work_root(link, self.run), link)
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

    def test_absolute_outside_path_is_refused(self):
        with self.assertRaises(PathEscape):
            assert_inside_work_root("/etc/passwd", self.run)


if __name__ == "__main__":
    unittest.main()
