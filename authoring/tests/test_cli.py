"""Check the two ways of accessing the example from an empty directory."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from archeval_authoring.bank_queue import FILES, ROOT

APP = Path(__file__).resolve().parents[1]


class CommandTests(unittest.TestCase):
    def invoke(self, folder, *args, status=0):
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(APP), *args],
            check=False,
            capture_output=True,
            cwd=folder,
            text=True,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout + result.stderr

    def test_no_working_directory_inputs(self):
        with TemporaryDirectory() as folder:
            result = self.invoke(folder, "check-example")
            for text in ("valid=0 reward=0", "valid=1 reward=0", "valid=1 reward=1"):
                self.assertIn(text, result)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_copy_only_listed_files_and_protect_edits(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "task"
            self.invoke(folder, "example", dest)
            actual = {
                p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()
            }
            self.assertEqual(actual, set(FILES))
            for name in actual:
                self.assertEqual((dest / name).read_bytes(), (ROOT / name).read_bytes())
                if name.endswith(".sh"):
                    self.assertTrue((dest / name).stat().st_mode & 0o100)
            draft = dest / "instruction.md"
            draft.write_text("my edits")
            self.assertIn(
                "Refusing to overwrite", self.invoke(folder, "example", dest, status=2)
            )
            self.assertEqual(draft.read_text(), "my edits")
            link = Path(folder) / "link"
            link.symlink_to(dest, target_is_directory=True)
            self.invoke(folder, "example", link, status=2)
            self.assertEqual(draft.read_text(), "my edits")
