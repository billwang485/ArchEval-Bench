"""Command line for the ArchEval Task Authoring Framework."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import bank_queue, harbor_runner, reviews, trials, workspace
from .demo import demo
from .gates import TARGET, Assessment
from .storage import JUDGES, RESULTS, clock, digest


def arguments():
    parser = argparse.ArgumentParser(
        prog="archeval-author",
        description="Build and review your own architecture task.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.2.0")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, description, *positionals):
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("directory", type=Path, help="Workspace directory")
        for key in positionals:
            cmd.add_argument(key)
        return cmd

    commands.add_parser("check-example", help="Exercise the bundled grader offline.")
    commands.add_parser(
        "now", help="Print the local time with offset for review records."
    )
    command("example", "Copy the fictional Harbor task to a new directory.")
    command("demo", "Simulate the review cycle in a new workspace.")
    init = command("init", "Start a new local task workspace.")
    source = init.add_mutually_exclusive_group(required=True)
    source.add_argument("--name", help="Name for a blank task")
    source.add_argument(
        "--example", action="store_true", help="Start with the bank-queue example"
    )
    command("approve", "Record a human approval of plan.toml.").add_argument(
        "--words", required=True
    )
    command("freeze", "Snapshot the current latest/ directory.")
    command("digest", "Compute a directory digest.")
    command("status", "List versions, missing checks, errors and violations.")
    gate = command("gate", "Check trial, ready or released.")
    gate.add_argument("step", choices=TARGET)
    gate.add_argument("version")
    start = command("review-start", "Prepare a review folder.", "checkpoint")
    start.add_argument("--judge", choices=JUDGES, required=True)
    start.add_argument("--identity", required=True)
    target = start.add_mutually_exclusive_group(required=True)
    target.add_argument("--version", default="")
    target.add_argument(
        "--draft", help="Path relative to the workspace for plan-review"
    )
    command(
        "review-record", "Validate and record a completed version review.", "folder"
    )
    decide = command(
        "decide", "Record an actual human decision.", "version", "checkpoint"
    )
    decide.add_argument("--result", choices=RESULTS, required=True)
    decide.add_argument("--words", required=True)
    decide.add_argument("--evidence", required=True)
    begin = command(
        "trial-start",
        "Check permission and log the start of an external trial.",
        "version",
        "id",
    )
    for arg in ("agent", "model", "dump"):
        begin.add_argument("--" + arg, required=True)
    begin.add_argument("--effort", default="")
    end = command("trial-end", "Log an external trial result.", "id")
    outcome = end.add_mutually_exclusive_group(required=True)
    outcome.add_argument(
        "--reward", type=Path, help="JSON file containing the numerical results"
    )
    outcome.add_argument("--incomplete", action="store_true")
    check = command(
        "harbor-check",
        "Run the reference solution or a scripted example in Docker.",
        "version",
        "id",
    )
    check.add_argument(
        "--script",
        type=Path,
        help="Use this solve.sh instead of the reference solution",
    )
    check.add_argument(
        "--expect",
        required=True,
        type=json.loads,
        help="Expected scores as a JSON object",
    )
    check.add_argument("--reason", help="Expected verifier stdout substring")
    run = command(
        "harbor-trial",
        "Run one model agent in Docker after the trial gate.",
        "version",
        "id",
    )
    run.add_argument("--agent", choices=harbor_runner.AGENTS, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--effort", default="", choices=("low", "medium", "high", "xhigh"))
    return parser


def show_gate(result):
    for issue in result["reasons"]:
        print(issue.message, file=sys.stderr)
    for line in result["stdout"]:
        print(line)
    return result["exit_code"]


def execute(args):
    op = args.command
    if op == "now":
        print(clock())
        return 0
    if op == "check-example":
        bank_queue.exercise()
        return 0
    root = args.directory
    if op == "demo":
        demo(root)
    elif op == "example":
        bank_queue.copy_example(root)
        print(f"Created {root}")
    elif op == "digest":
        print(digest(root))
    elif op == "init":
        task = workspace.create(root, args.name or "bank-queue", args.example)
        print(f"Edit {root / 'plan.toml'} and {task.latest}")
    else:
        task, simulation = workspace.load(root)
        if simulation:
            print(
                "Simulation only. This workspace contains fictional evidence.",
                file=sys.stderr,
            )
            if op not in ("gate", "status"):
                raise ValueError(
                    "Use init to create a workspace for your own decisions"
                )
        if op == "harbor-check":
            print(
                harbor_runner.run(
                    task,
                    args.version,
                    args.id,
                    script=args.script,
                    expected=args.expect,
                    reason=args.reason,
                )
            )
            return 0
        if op == "harbor-trial":
            print(
                harbor_runner.run(
                    task,
                    args.version,
                    args.id,
                    agent=args.agent,
                    model=args.model,
                    effort=args.effort,
                )
            )
            return 0
        if op == "status":
            state = Assessment(task).status()
            print(
                task.name,
                "plan approved"
                if state["plan_approved"]
                else "awaiting human plan approval",
            )
            for v in state["versions"]:
                print(f"v{v['version']}  {v['level']}  ({v['runs']} trial runs)")
                for kind in ("missing", "notes"):
                    for item in v[kind]:
                        print(f"  {kind}  {item.message}")
            for kind in ("errors", "violations"):
                for item in state[kind]:
                    print(kind, item.message, file=sys.stderr)
            return state["exit_code"]
        if op == "gate":
            return show_gate(Assessment(task).gate(args.step, args.version))
        if op == "approve":
            row = workspace.approve(task, args.words)
        elif op == "freeze":
            row = task.freeze()
        elif op == "decide":
            row = reviews.decide(
                task,
                args.version,
                args.checkpoint,
                args.result,
                args.words,
                args.evidence,
            )
        elif op == "review-start":
            print(
                reviews.start(
                    task,
                    args.checkpoint,
                    args.judge,
                    args.identity,
                    args.version,
                    args.draft,
                )
            )
            return 0
        elif op == "review-record":
            row = reviews.record(task, args.folder)
        elif op == "trial-start":
            return show_gate(
                trials.begin(
                    task,
                    args.version,
                    args.id,
                    args.dump,
                    args.agent,
                    args.model,
                    args.effort,
                )
            )
        elif op == "trial-end":
            reward = {} if args.incomplete else json.loads(args.reward.read_bytes())
            row = trials.finish(task, args.id, reward, not args.incomplete)
        print(
            f"Recorded {op} for {task.name}",
            row.get("version", ""),
            row.get("sha256", ""),
        )
    return 0


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except FileExistsError as error:
        parser.error(f"Refusing to overwrite {error.filename}")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
