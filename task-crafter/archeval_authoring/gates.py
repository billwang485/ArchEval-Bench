"""Evaluate a history at the current time and at each relevant past decision."""

import re

from .records import History
from .storage import HUMAN, PRE, RULES, Issue, digest, references, version_key

LEVELS = ("no approved plan", "plan approved", "trial allowed", "ready", "released")
TARGET = {"trial": 2, "ready": 3, "released": 4}


def passed(row):
    return row and row["result"] in ("pass", "accepted")


def cited(task):
    path = task.folder / "README.md"
    if not path.is_file():
        return False
    match = re.search(
        r"^## Citation[ \t]*\n(.*?)(?=^## |\Z)",
        path.read_text(),
        re.MULTILINE | re.DOTALL,
    )
    return bool(match and re.search(r"https?://\S", match[1]))


def answers(runs, levels):
    results = [r for r in runs if r["reward"]]

    def counts(group):
        valid = [r["reward"] for r in group if r["reward"].get("valid") == 1]
        met = sum(all(x.get(f"reaches_level_{n}") == 1 for n in levels) for x in valid)
        return len(group), len(valid), met

    agents = sorted({r["agent"] for r in results})
    detail = ""
    if len(agents) > 1:
        parts = []
        for agent in agents:
            n, v, m = counts([r for r in results if r["agent"] == agent])
            parts.append(
                f"{agent or 'agent not recorded'}: {n} trial(s), {v} valid, {m} reached every baseline"
            )
        detail = " [" + "; ".join(parts) + "]"
    n, v, m = counts(results)
    question = (
        "Should the baseline change or is this version complete?"
        if m
        else (
            "Does the lower score warrant changing the plan?"
            if v
            else "No valid trial. Should the plan change?"
        )
    )
    return n, f"{v} valid, {m} reached every baseline{detail}", question


class Assessment:
    def __init__(self, task):
        self.task = task
        self.history = h = History(task)
        self.human = HUMAN | {k for k, v in h.config.items() if v == "human"}
        if h.plans:
            self.human.update(
                k for k in h.plans[-1]["human_checkpoints"] if isinstance(k, str)
            )
        self.violations = []
        for run in h.runs:
            missing = self.trial_missing(run["version"], run["time"])
            run["allowed"] = not missing
            if missing:
                reason = ", ".join(m.message for m in missing)
                self.violations.append(
                    Issue(
                        "R10.6",
                        f"Run {run['id']} on v{run['version']} started before approval: {reason}",
                    )
                )
        self.states = [self.evaluate(v) for v in h.versions]

    def decision(self, version, check, until=None):
        # max prefers the human, then time, then the last inserted row.
        rows = [
            r
            for r in self.history.checks
            if r["version"] == version
            and r["checkpoint"] == check
            and (until is None or r["time"] <= until)
            and (check not in self.human or r["judge"] == "human")
        ]
        return max(
            reversed(rows),
            key=lambda r: (r["judge"] == "human", r["time"]),
            default=None,
        )

    def describe(self, check, row):
        if row:
            return f"{check}: {row['result']} ({row['judge']})"
        return (
            f"{check}: no human decision"
            if check in self.human
            else f"{check}: no decision"
        )

    def trial_missing(self, version, until=None):
        pending = []
        if not any(until is None or r["time"] <= until for r in self.history.plans):
            pending.append(Issue("R10.3", "A human needs to approve the plan"))
        for name in PRE:
            row = self.decision(version, name, until)
            if not passed(row):
                pending.append(Issue("R10.4", self.describe(name, row)))
        return pending

    def readiness(self, version, runs, levels, until=None):
        relevant = [r for r in runs if until is None or r["time"] <= until]
        if not any(r["allowed"] for r in relevant):
            return Issue("R10.7", "post-run: no allowed trial run"), None
        latest = max(r["time"] for r in relevant)
        analysis = self.decision(version, "post-run", until)
        if not passed(analysis):
            return Issue("R10.7", self.describe("post-run", analysis)), None
        if analysis["started"] < latest:
            return Issue(
                "R10.7", "post-run: review predates the latest trial run"
            ), None
        framework = self.history.pins.get(version, {}).get("framework", "")
        if not levels or not framework or version_key(framework) < version_key(RULES):
            return None, analysis["time"]
        verdict = self.decision(version, "trial-verdict", until)
        if not verdict:
            n, stats, question = answers(relevant, levels)
            return Issue(
                "R10.9",
                f"trial-verdict: no human decision ({n} trial(s), {stats}: {question})",
            ), None
        if not passed(verdict):
            return Issue("R10.9", self.describe("trial-verdict", verdict)), None
        if verdict["started"] < latest or verdict["time"] < analysis["time"]:
            return Issue(
                "R10.9",
                "trial-verdict: repeat the human decision after the latest analysis",
            ), None
        return None, verdict["time"]

    def evaluate(self, version):
        h = self.history
        frozen = self.task.frozen(version)
        runs = [r for r in h.runs if r["version"] == version]
        notes = []

        def state(level, *missing):
            return {
                "version": version,
                "level": LEVELS[level],
                "runs": len(runs),
                "notes": notes,
                "missing": list(missing),
            }

        try:
            levels = references(frozen)
        except (OSError, ValueError, AttributeError) as e:
            return state(0, Issue("R10.15", f"Unreadable task.toml: {e}"))
        if levels:
            n, stats, _ = answers(runs, levels)
            if n:
                notes.append(Issue("R10.10", f"trials: {n} with a result, {stats}"))
        if not h.plans:
            return state(0, Issue("R10.3", "A human needs to approve the plan"))
        pending = self.trial_missing(version)
        pin = h.pins.get(version)
        if pin and digest(frozen) != pin["sha256"]:
            return state(
                1,
                *pending,
                Issue("R10.5", f"Frozen files differ from the v{version} digest"),
            )
        release = self.decision(version, "release")
        problem, ready_at = self.readiness(version, runs, levels)
        # A valid earlier release survives later trials and check failures.
        if passed(release) and cited(self.task):
            at = release["time"]
            if (
                not self.trial_missing(version, at)
                and not self.readiness(version, runs, levels, at)[0]
            ):
                extra = sum(r["time"] > at for r in runs)
                if extra and problem:
                    check = "post-run" if problem.rule == "R10.7" else "trial-verdict"
                    row = self.decision(version, check)
                    reason = (
                        "failed after release"
                        if row and not passed(row) and row["time"] > at
                        else f"{extra} later run(s) await review"
                    )
                    notes.append(
                        Issue("R10.13", f"{check}: {reason}. The local release stands.")
                    )
                return state(4)
        if pending:
            return state(1, *pending)
        if problem:
            return state(2, problem)
        if not passed(release):
            return state(3, Issue("R10.11", self.describe("release", release)))
        if release["time"] < ready_at:
            return state(3, Issue("R10.11", "Release decision predates readiness"))
        if not cited(self.task):
            return state(
                3, Issue("R10.14", "Add a link under ## Citation in the task README.md")
            )
        return state(4)

    def status(self):
        return {
            "versions": self.states,
            "errors": self.history.errors,
            "violations": self.violations,
            "plan_approved": bool(self.history.plans),
            "exit_code": int(bool(self.history.errors or self.violations)),
        }

    def gate(self, step, version):
        version = version.removeprefix("v")
        reasons = []
        output = []
        current = next((s for s in self.states if s["version"] == version), None)
        if self.history.errors:
            reasons = [
                Issue("R6.3", "error  " + item.message, item.rule)
                for item in self.history.errors
            ]
        else:
            reasons.extend(self.violations)
            if not current:
                reasons.append(Issue("R11.1", f"Unknown version {version}"))
            else:
                label = f"{self.task.name} v{version}: {current['level']}"
                if LEVELS.index(current["level"]) >= TARGET[step]:
                    output.append(label)
                else:
                    reasons.append(Issue("R11.1", f"{label} does not permit {step}"))
                    reasons.extend(current["missing"])
        return {
            "allowed": bool(output),
            "exit_code": int(not output),
            "stdout": output,
            "reasons": reasons,
        }
