"""Exercise the CLI from an empty working directory."""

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

    def test_simulation_and_tampering(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "demo"
            log = self.invoke(folder, "demo", root)
            self.assertIn("Fault reproduced", log)
            self.assertIn("v1.1.0 released: allowed", log)
            self.assertIn("Simulation only", self.invoke(folder, "status", root))
            self.invoke(folder, "gate", root, "released", "1.1.0")
            self.invoke(folder, "gate", root, "trial", "1.0.0", status=1)
            self.invoke(folder, "approve", root, "--words", "New", status=2)
            self.invoke(folder, "demo", root, status=2)
            frozen = root / "tasks/bank-queue/working/v1.1.0"
            (frozen / "instruction.md").write_text("Changed")
            self.assertIn(
                "digest", self.invoke(folder, "gate", root, "trial", "1.1.0", status=1)
            )

    def test_blank_workspace_and_incomplete_plan(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "blank"
            self.invoke(folder, "init", root, "--name", "../escape", status=2)
            self.assertFalse(root.exists())
            self.invoke(folder, "init", root, "--name", "buffer")
            self.invoke(folder, "approve", root, "--words", "Approved", status=2)
            self.invoke(folder, "freeze", root, status=2)
            self.assertFalse((root / "tasks/buffer/working").exists())
            self.assertEqual((root / ".state/records/buffer.toml").read_bytes(), b"")

    def test_manual_commands_and_external_trial(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "experiment"

            def run(op, *args, status=0):
                return self.invoke(folder, op, root, *args, status=status)

            version = "1.0.0"

            def decide(check):
                run(
                    "decide",
                    version,
                    check,
                    "--result",
                    "pass",
                    "--words",
                    "Fictional approval",
                    "--evidence",
                    "Sample observation",
                )

            run("init", "--example")
            run("freeze")
            self.assertIn("approve the plan", run("gate", "trial", version, status=1))
            run("approve", "--words", "Fictional plan approval")
            start = (
                "trial-start",
                version,
                "run-1",
                "--dump",
                "evidence/1",
                "--agent",
                "example",
                "--model",
                "sample",
            )
            run(*start, status=1)
            for check in ("information", "objectivity", "environment"):
                decide(check)
            self.assertIn("reward-hacking", run(*start, status=1))
            decide("reward-hacking")
            run(*start)
            run(*start, status=2)
            scores = root / "result.json"
            scores.write_text('{"valid": 1, "reaches_level_1": 1}')
            run("trial-end", "run-1", "--reward", scores)
            run("trial-end", "run-1", "--reward", scores, status=2)
            decide("post-run")
            self.assertIn(
                "1 reached every baseline", run("gate", "ready", version, status=1)
            )
            decide("trial-verdict")
            run("gate", "ready", version)
            decide("release")
            self.assertIn("Citation", run("gate", "released", version, status=1))
            (root / "tasks/bank-queue/README.md").write_text(
                "## Citation\n\nhttps://example.org/\n"
            )
            run("gate", "released", version)

    def test_review_commands(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "review"
            self.invoke(folder, "init", root, "--example")
            self.invoke(folder, "freeze", root)
            ref = self.invoke(
                folder,
                "review-start",
                root,
                "information",
                "--version",
                "1.0.0",
                "--judge",
                "subagent",
                "--identity",
                "Sample",
            ).strip()
            review = root / ".state" / ref
            self.invoke(folder, "review-record", root, ref, status=2)
            meta = review / "review.toml"
            at = self.invoke(folder, "now").strip()
            updated = (
                meta.read_text()
                .replace('result = ""', 'result = "pass"')
                .replace('at = ""', f'at = "{at}"')
                .replace('summary = ""', 'summary = "Visible inputs suffice."')
            )
            meta.write_text(updated)
            (review / "report.md").write_text("Checked the trace and timing model.")
            self.invoke(folder, "review-record", root, ref)
            self.invoke(folder, "review-record", root, ref, status=2)
            self.invoke(folder, "status", root)
            meta.write_text(updated + "\n")
            self.assertIn(
                "changed review", self.invoke(folder, "status", root, status=1)
            )
