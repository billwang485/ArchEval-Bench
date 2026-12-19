"""Review evidence and human decisions for a single local task."""

import hashlib
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from .storage import (
    CHECKS,
    HUMAN,
    JUDGES,
    RESULTS,
    Issue,
    Refused,
    atomic,
    clock,
    digest,
    fields,
    file_hash,
    instant,
    read,
    require,
    text,
)


def catalogue(task):
    checks = {
        k: {"record": "checks", "human": k in HUMAN, "parts": [], "spec": f"{k}/1"}
        for k in CHECKS
    }
    checks["reward-hacking"]["parts"] = ["architecture", "infrastructure"]
    checks["plan-review"] = {
        "record": "folder",
        "human": False,
        "parts": [],
        "spec": "plan-review/1",
    }
    for path in (task.folder / "checks").glob("*/check.toml"):
        name = path.parent.name
        row = read(path)
        parts = row.get("parts", [])
        judges = row.get("judges", [])
        applies = row.get("applies")
        if applies not in ("all", "new-versions"):
            date.fromisoformat(str(applies))

        def names(items):
            return (
                isinstance(items, list)
                and all(
                    isinstance(i, str) and re.fullmatch("[a-z0-9][a-z0-9-]*", i)
                    for i in items
                )
                and len(set(items)) == len(items)
            )

        valid = (
            names([name])
            and name not in (*checks, "plan", "run-review", "archeval-2026")
            and text(row.get("label"))
            and text(row.get("title"))
            and row.get("status") == "custom"
            and row.get("gate") == "none"
            and row.get("record") in ("checks", "folder")
            and row.get("target") in ("plan", "version", "runs")
            and row.get("stage")
            in ("plan", "pre-trial", "after-runs", "release", "after-evaluation")
            and names(judges)
            and "human" in judges
            and set(judges) <= {"human", "ai"}
            and type(row.get("order")) is int
            and re.fullmatch(r"\d+\.\d+\.\d+", text(row.get("since")))
            and (
                "parts" not in row
                or (names(parts) and len(parts) >= 2 and row["record"] == "checks")
            )
            and len(row.get("part_labels", parts)) == len(parts)
        )
        require(valid, "R2.3", f"Invalid custom check {name}")
        header = path.with_name("SPEC.md").read_text().partition("\n")[0]
        match = re.fullmatch(r"<!-- spec: (" + name + r"/\d+) -->", header)
        require(match, "R2.3", f"Missing revision header for {name}")
        checks[name] = {
            "record": row["record"],
            "human": judges == ["human"],
            "parts": parts,
            "spec": match[1],
        }
    return checks


def decide(task, version, checkpoint, result, words, evidence, now=None):
    version = version.removeprefix("v")
    require(task.record.is_file(), "R9.1", "Missing task record")
    require(task.frozen(version).is_dir(), "R9.1", f"Unknown version {version}")
    require(
        catalogue(task).get(checkpoint, {}).get("record") == "checks",
        "R9.1",
        "Unknown decision checkpoint",
    )
    require(result in RESULTS, "R9.1", "Invalid decision")
    require(
        text(words) and text(evidence),
        "R9.1",
        "Record the human decision and its evidence",
    )
    row = {
        "checkpoint": checkpoint,
        "version": version,
        "judge": "human",
        "result": result,
        "words": words,
        "evidence": evidence,
        "at": now or clock(),
    }
    task.require_frozen(version)
    task.append("checks", row)
    return row


def start(task, checkpoint, judge, judge_identity, version="", draft=None, now=None):
    checks = catalogue(task)
    require(
        checkpoint == "plan" or checkpoint in checks,
        "R7.2",
        f"Unknown review {checkpoint}",
    )
    require(
        checkpoint != "plan",
        "R4.5",
        "Use plan-review for drafts or approve for a human plan decision",
    )
    info = checks[checkpoint]
    require(judge in JUDGES, "R7.2", "Invalid judge")
    require(
        judge == "human" or not info["human"], "R3.6", f"{checkpoint} requires a human"
    )
    now = now or clock()
    row = {
        "checkpoint": checkpoint,
        "task": task.name,
        "judge": judge,
        "judge_identity": judge_identity,
        "spec": info["spec"],
        "started_at": now,
    }
    if checkpoint == "plan-review":
        require(draft, "R7.2", "Provide a draft")
        contents = (task.root / draft).read_bytes()
        require(contents.strip(), "R7.2", "Empty draft")
        row["draft_sha256"] = hashlib.sha256(contents).hexdigest()
        group = "plan"
    else:
        version = version.removeprefix("v")
        frozen = task.frozen(version)
        require(frozen.is_dir(), "R7.2", f"Version {version} does not exist")
        current = digest(frozen)
        pins = read(task.record).get("versions", []) if task.record.is_file() else []
        pin = next(
            (
                v["sha256"]
                for v in reversed(pins)
                if v.get("version", "").removeprefix("v") == version and v.get("sha256")
            ),
            None,
        )
        require(
            not pin or pin.removeprefix("sha256:") == current,
            "R7.2",
            "Frozen files changed. Restore them or freeze a new version.",
        )
        row.update(version=version, version_sha256=current)
        group = "v" + version
    base = task.reviews / group
    require(not base.is_symlink(), "R7.2", "Unexpected review directory link")
    base.mkdir(parents=True, exist_ok=True)
    prefix = checkpoint + "-" + instant(now).strftime("%Y%m%dT%H%M")
    number = 1
    while True:
        folder = base / (prefix if number == 1 else f"{prefix}-{number}")
        try:
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
    if group == "plan":
        (folder / "draft.md").write_bytes(contents)
    for part in ["", *info["parts"]]:
        sub = folder / part
        (sub / "artifacts").mkdir(parents=True)
        template = fields(dict(row, result="", at="", summary="", words=""))
        atomic(sub / "review.toml", template)
    return folder.relative_to(task.state).as_posix()


def report(folder):
    path = folder / "report.md"
    return not path.is_symlink() and path.is_file() and bool(path.read_bytes().strip())


def review_path(task, name):
    p = (task.state / name).resolve()
    require(
        p.is_relative_to(task.state / "checks")
        and p != task.state / "checks"
        and not Path(name).is_absolute(),
        "R7.6",
        "Review must be inside checks/",
    )
    return p


def combine(folder, data, parts):
    issues = []
    rows = []
    reports = []
    findings = []
    for part in parts:
        sub = folder / part
        require(not sub.is_symlink(), "R7.5", "Unexpected link to review part")
        row = read(sub / "review.toml")
        rows.append(row)
        for ok, msg in [
            (row.get("result") in ("pass", "fail"), "Set result to pass or fail"),
            (text(row.get("summary")), "Missing summary"),
        ]:
            if not ok:
                issues.append(Issue("R7.5", f"{part}: {msg}"))
        try:
            instant(row.get("at"))
        except ValueError:
            issues.append(Issue("R7.5", f"{part}: Invalid finish time"))
        if not report(sub):
            issues.append(Issue("R7.5", f"{part}: Write report.md"))
        else:
            reports.append((sub / "report.md").read_text())
        findings.extend(dict(f, part=part) for f in row.get("findings", []))
    if issues:
        raise Refused(*issues)
    data.update(
        result="fail" if any(r["result"] == "fail" for r in rows) else "pass",
        at=max(rows, key=lambda r: instant(r["at"]))["at"],
        summary=" ".join(
            p + ": " + " ".join(r["summary"].split()) for p, r in zip(parts, rows)
        ),
        findings=findings,
    )
    for key in ("inputs", "rechecked"):
        data[key] = sorted({x for r in rows for x in r.get(key, [])})
    atomic(folder / "review.toml", fields(data))
    atomic(folder / "report.md", "\n\n".join(reports))


def record(task, folder):
    path = review_path(task, folder)
    folder = path.relative_to(task.state).as_posix()
    meta = path / "review.toml"
    require(meta.is_file() and not meta.is_symlink(), "R7.6", "Missing review.toml")
    if task.record.is_file():
        require(
            not any(
                r.get("review") == folder for r in read(task.record).get("checks", [])
            ),
            "R7.6",
            "Review already recorded",
        )
    data = read(meta)
    check = text(data.get("checkpoint"))
    info = catalogue(task).get(check, {})
    who = data.get("judge")
    parts = info.get("parts", [])
    if who != "human" and parts:
        require(
            all((path / p).is_dir() for p in parts),
            "R7.5",
            "All review parts are required",
        )
        combine(path, data, parts)
    version = text(data.get("version"))
    result = data.get("result")
    issues = []

    def check_that(ok, msg, rule="R7.6"):
        if not ok:
            issues.append(Issue(rule, msg))

    check_that(
        data.get("task") == task.name and path.parent == task.reviews / ("v" + version),
        "Wrong task or version for this review",
    )
    check_that(
        info.get("record") == "checks"
        and re.fullmatch(re.escape(check) + r"-\d{8}T\d{4}(-\d+)?", path.name),
        "Checkpoint does not match the review folder",
    )
    check_that(who in JUDGES, "Invalid judge")
    check_that(result in RESULTS, "Set result to pass, fail or accepted")
    check_that(
        who == "human" or result != "accepted", "Only a human may accept", "R3.3"
    )
    check_that(who != "human" or text(data.get("words")), "Record the human's words")
    try:
        at = instant(data.get("at"))
        check_that(
            at <= datetime.now().astimezone() + timedelta(minutes=5),
            "Finish time is in the future",
        )
        check_that(
            at >= instant(data.get("started_at")), "Review ends before it starts"
        )
    except ValueError:
        issues.append(Issue("R7.6", "Check start and finish times with UTC offsets"))
    check_that(text(data.get("summary")), "Missing summary")
    check_that(report(path), "Missing or empty report.md")
    if issues:
        raise Refused(*issues)
    require(
        digest(task.frozen(version)) == data.get("version_sha256"),
        "R7.6",
        "Files changed during review",
    )
    require(task.record.is_file(), "R7.6", "Missing task record")
    row = {
        "checkpoint": check,
        "version": version,
        "judge": who,
        "result": result,
        "at": data["at"],
        "review": folder,
        "evidence": f"{data['summary'].strip()} Report: {folder}/report.md",
        "review_sha256": file_hash(meta),
    }
    if data.get("spec"):
        row["spec"] = data["spec"]
    if who == "human":
        row["words"] = data["words"]
    task.require_frozen(version)
    task.append("checks", row, unique=("review", "R7.6"))
    return row


def verify(task, row, at):
    """Return the reviewed digest and start time, independent of today's spec revision."""
    name = text(row.get("review"))
    expected = text(row.get("review_sha256")).removeprefix("sha256:")
    if not (name and expected):
        raise ValueError("Missing review folder or review_sha256")
    folder = review_path(task, name)
    meta = folder / "review.toml"
    if meta.is_symlink() or not meta.is_file() or file_hash(meta) != expected:
        raise ValueError(f"Missing or changed review.toml in {name}")
    body = read(meta)
    for key in ("task", "checkpoint", "version", "judge", "result"):
        actual = body.get(key)
        if key == "version":
            actual = text(actual).removeprefix("v")
        if actual != (task.name if key == "task" else row[key]):
            raise ValueError(f"Review disagrees on {key}")
    if instant(body.get("at")) != at:
        raise ValueError("Review finish time differs from record")
    started = instant(body["started_at"]) if body.get("started_at") else at
    if started > at or not report(folder):
        raise ValueError("Invalid review timing or missing report")
    sha = text(body.get("version_sha256")).removeprefix("sha256:")
    if not sha:
        raise ValueError("Missing reviewed digest")
    return folder, sha, started
