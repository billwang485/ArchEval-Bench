"""Create a new author workspace, and record an explicitly approved plan."""

from . import bank_queue
from .records import History
from .storage import Refused, Task, clock, fields, read, require, text


def create(root, name, example=False, simulation=False):
    task = Task(root, name)
    root.mkdir(mode=0o700)
    task.record.parent.mkdir(parents=True)
    task.record.touch()
    task.folder.mkdir(parents=True)
    (root / ".gitignore").write_text("/.state/\n/evidence/\n")
    (root / "archeval.toml").write_text(
        fields({"name": name, "simulation": simulation}) + "\n[checkpoints]\n"
    )
    plan = {
        "expectation": "",
        "problem": "",
        "baseline": "",
        "baseline_reason": "",
        "cases": "",
        "cases_mode": "production",
        "baseline_tuning": "",
        "reviews": [],
        "exceptions": [],
        "human_checkpoints": [],
    }
    if example:
        bank_queue.copy_example(task.latest)
        plan.update(
            expectation="Bounded reordering can save row opens on this trace.",
            problem="Issue eight requests on two banks within 20 cycles with two requests of lookahead.",
            baseline="Issue in input order, 32 cycles.",
            baseline_reason="Deterministic comparison on the same trace.",
            cases="One public trace for development and scoring. No holdout.",
            cases_mode="classic",
        )
        with (task.latest / "task.toml").open("a") as stream:
            stream.write("\n[[metadata.archeval.reference_levels]]\nlevel = 1\n")
    else:
        task.latest.mkdir()
        for directory in ("solution", "environment", "tests"):
            (task.latest / directory).mkdir()
        (task.latest / "task.toml").write_text(
            f'schema_version = "1.4"\n\n[task]\nname = "example/{name}"\nversion = "1.0.0"\n'
        )
        (task.latest / "instruction.md").write_text(
            "# Task\n\nDescribe the objective, constraints and required submission here.\n"
        )
    (task.folder / "README.md").write_text(
        f"# {name}\n\n## Citation\n\nAdd the source and its link before release.\n"
    )
    (root / "plan.toml").write_text(fields(plan))
    return task


def load(root):
    cfg = read(root / "archeval.toml")
    return Task(root, cfg["name"]), cfg.get("simulation", False)


def approve(task, words):
    plan = read(task.root / "plan.toml")
    keys = ("expectation", "problem", "baseline", "cases")
    for key in keys:
        require(text(plan.get(key)), "R4.1", f"Complete {key} in plan.toml")
    require(text(words), "R4.1", "Supply the human approval text")
    require(
        plan.get("cases_mode") in ("classic", "production")
        and isinstance(plan.get("baseline_tuning"), str)
        and isinstance(plan.get("reviews"), list),
        "R4.2",
        "State case type, tuning protocol and draft reviews",
    )
    allowed = (
        *keys,
        "baseline_reason",
        "cases_mode",
        "pair",
        "baseline_tuning",
        "reviews",
        "exceptions",
        "human_checkpoints",
    )
    require(set(plan) <= set(allowed), "R4.2", "Unexpected plan field")
    row = dict(plan, words=words, at=clock())
    history = History(task)
    history.prefix = "Draft plan"
    history.plan(row)
    if history.errors:
        raise Refused(*history.errors)
    task.append("plan", row)
    return row
