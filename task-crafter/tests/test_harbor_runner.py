"""Offline transport and evidence tests. No container daemon or provider account."""

import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from archeval_authoring import harbor_runner as runner
from archeval_authoring import reviews, workspace
from archeval_authoring.storage import PRE, digest, read


class RunnerTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "study"
        self.task = workspace.create(self.root, "bank-queue", example=True)
        self.v = "1.0.0"
        self.pin = self.task.freeze()["sha256"]
        self.obs = {"valid": 1, "reward": 1}
        self.fault = ""
        self.mock_tools = patch.object(
            runner, "tools", return_value={"harbor": "0.28.0"}
        )
        self.tools = self.mock_tools.start()
        self.addCleanup(self.mock_tools.stop)
        self.mock_run = patch.object(runner.subprocess, "run", side_effect=self.respond)
        self.launch = self.mock_run.start()
        self.addCleanup(self.mock_run.stop)

    def allow(self):
        workspace.approve(self.task, "Test fixture for the gate.")
        for name in PRE:
            reviews.decide(
                self.task,
                self.v,
                name,
                "pass",
                "Fixture approval.",
                "Synthetic evidence.",
            )

    def respond(self, cmd, cwd, **kwargs):
        def flag(key):
            return cmd[cmd.index(key) + 1]

        self.assertEqual(flag("-e"), "docker")
        self.assertEqual(flag("-n"), "1")
        self.assertEqual(flag("-r"), "0")
        self.assertIn("--enable-verification", cmd)
        self.assertEqual(kwargs["env"]["HARBOR_TELEMETRY"], "0")
        if self.fault == "exit":
            return CompletedProcess(cmd, 2)
        path = cwd / "jobs/run/trial"
        report = path / "verifier"
        report.mkdir(parents=True)
        art = path / "artifacts"
        art.mkdir()
        manifest = [
            {
                "source": "/app/schedule.json",
                "destination": "artifacts/schedule.json",
                "type": "file",
                "status": "ok",
            }
        ]
        if self.fault == "collection":
            manifest[0]["status"] = "error"
        if self.fault == "omitted":
            manifest = []
        if self.fault != "file":
            (art / "schedule.json").write_text("[]")
        (art / "manifest.json").write_text(json.dumps(manifest))
        if self.fault != "missing":
            (report / "reward.json").write_text(
                json.dumps(self.obs if self.fault != "conflict" else {"valid": 0})
            )
        (report / "test-stdout.txt").write_text("Expected eight request IDs")
        done = {"finished_at": "2026-12-01T12:00:00Z"}
        model = flag("-m") if "-m" in cmd else None
        agent = flag("-a")
        data = {
            "config": {
                "environment": {"type": "docker"},
                "agent": {"name": agent, "model_name": model},
                "task": {"path": flag("-p")},
                "verifier": {"disable": False},
            },
            "trial_name": "trial",
            "agent_info": {"name": agent, "version": "1"},
            "reward_valid": True,
            "agent_execution": done,
            "verifier": done,
            "exception_info": {"exception_type": "RuntimeError"}
            if self.fault == "exception"
            else None,
            "verifier_result": {"rewards": self.obs},
            "verifier_environment_mode": "separate",
        }
        (path / "result.json").write_text(json.dumps(data))
        if self.fault == "changed":
            (Path(flag("-p")) / "instruction.md").write_text("modified")
        if self.fault == "duplicate":
            (path.parent / "two").mkdir()
            (path.parent / "two/result.json").write_text("{}")
        return CompletedProcess(cmd, 0)

    def trial(self, key):
        return runner.run(
            self.task, self.v, key, agent="codex", model="example/model", effort="high"
        )

    def test_no_dispatch_before_approval(self):
        with self.assertRaisesRegex(ValueError, "approve"):
            self.trial("unapproved")
        self.tools.assert_not_called()
        self.launch.assert_not_called()
        self.assertNotIn("runs", read(self.task.record))

    def test_checks_do_not_create_trials_or_change_version(self):
        ref = runner.run(self.task, self.v, "reference", expected=self.obs)
        self.assertEqual(json.loads(ref.read_bytes())["status"], "matched")
        self.obs = {"valid": 0, "reward": 0}
        script = self.root / "reject.sh"
        script.write_text("exit 0")
        params = {"script": script, "expected": self.obs}
        with self.assertRaisesRegex(ValueError, "reason"):
            runner.run(self.task, self.v, "bad", **params)
        with self.assertRaisesRegex(ValueError, "explanation"):
            runner.run(
                self.task, self.v, "wrong", reason="not the intended reason", **params
            )
        path = runner.run(
            self.task, self.v, "invalid", reason="Expected eight", **params
        )
        self.assertNotEqual(json.loads(path.read_bytes())["executed_sha256"], self.pin)
        self.assertEqual(digest(self.task.frozen(self.v)), self.pin)
        self.assertNotIn("runs", read(self.task.record))

    def test_scored_invalid_submission_and_duplicate_run(self):
        self.allow()
        self.obs = {"valid": 0, "reward": 0}
        path = self.trial("real")
        self.assertEqual(json.loads(path.read_bytes())["status"], "scored")
        rows = read(self.task.record)["runs"]
        self.assertEqual([r["ran_through"] for r in rows], [False, True])
        self.assertEqual(rows[-1]["reward"], self.obs)
        with self.assertRaises(FileExistsError):
            self.trial("real")
        self.launch.assert_called_once()

    def test_incomplete_evidence_never_counts_as_a_score(self):
        self.allow()
        for issue in (
            "exit",
            "exception",
            "changed",
            "duplicate",
            "collection",
            "omitted",
            "file",
            "missing",
            "conflict",
        ):
            with self.subTest(issue=issue):
                self.fault = issue
                with self.assertRaises(ValueError):
                    self.trial(issue)
                row = read(self.task.record)["runs"][-1]
                self.assertEqual(row["id"], issue)
                self.assertFalse(row["ran_through"])
                self.assertFalse(row["reward"])
                summary = self.root / "evidence" / issue / "summary.json"
                self.assertEqual(
                    json.loads(summary.read_bytes())["status"], "incomplete"
                )

    def test_wrong_scores_and_changed_files(self):
        with self.assertRaisesRegex(ValueError, "scores"):
            runner.run(self.task, self.v, "wrong", expected={"valid": 1, "reward": 0})
        (self.task.frozen(self.v) / "instruction.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "restore"):
            runner.run(self.task, self.v, "stale", expected=self.obs)
        self.launch.assert_called_once()
