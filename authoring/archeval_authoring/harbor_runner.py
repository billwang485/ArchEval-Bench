"""Execute one local Harbor job and verify the evidence before recording a result."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

from . import trials
from .gates import Assessment
from .storage import atomic, clock, digest, file_hash, plain, read

AGENTS = ("codex", "terminus-2", "claude-code", "gemini-cli")
HARBOR_VERSION = "0.28.0"


def tools():
    def query(*command):
        return subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()

    harbor = query("harbor", "--version")
    if harbor != HARBOR_VERSION:
        raise ValueError(f"Use Harbor {HARBOR_VERSION}. Found {harbor}")
    server = json.loads(query("docker", "version", "--format", "{{json .Server}}"))
    if not any(c.get("Name") == "Engine" for c in server.get("Components", [])):
        raise ValueError("A running Docker Engine is required")
    compose = query("docker", "compose", "version", "--short")
    if int(compose.lstrip("v").split(".")[0]) < 2:
        raise ValueError("Use Docker Compose v2 or later")
    return {
        "harbor": harbor,
        "docker": server["Version"],
        "compose": compose,
        "buildx": query("docker", "buildx", "version"),
    }


def scores(data):
    if (
        not isinstance(data, dict)
        or not data
        or any(
            type(v) not in (int, float, bool) or not math.isfinite(v)
            for v in data.values()
        )
    ):
        raise ValueError("Expected a nonempty object of finite numerical scores")
    return data


def inside(root, name):
    p = root / name
    if not p.resolve().is_relative_to(root) or p.resolve() != p or not p.is_file():
        raise ValueError(f"Missing or unsafe evidence file {name}")
    return p


def inspect_result(out, source, agent, model):
    results = list((out / "jobs" / "run").glob("*/result.json"))
    if len(results) != 1:
        raise ValueError("Expected exactly one Harbor trial result")
    path = inside(out, results[0].relative_to(out))
    folder = path.parent
    result = json.loads(path.read_bytes())
    if (
        result.get("exception_info") is not None
        or result.get("reward_valid") is not True
    ):
        raise ValueError("Harbor reported an exception or an invalid reward")
    cfg = result["config"]
    task_config = read(source / "task.toml")
    if (
        task_config.get("verifier", {}).get("environment_mode") == "separate"
        and result.get("verifier_environment_mode") != "separate"
    ):
        raise ValueError("Expected a separate verifier")
    if any(step.get("exception_info") for step in result.get("step_results") or []):
        raise ValueError("A Harbor step failed")
    if (
        cfg["environment"]["type"] != "docker"
        or cfg["verifier"]["disable"]
        or Path(cfg["task"]["path"]).resolve() != source
        or cfg["agent"]["name"] != agent
        or result["agent_info"]["name"] != agent
        or (model and cfg["agent"]["model_name"] != model)
    ):
        raise ValueError(
            "Harbor ran a different task, backend, agent, model or verifier configuration"
        )
    for stage in ("agent_execution", "verifier"):
        if not (result.get(stage) or {}).get("finished_at"):
            raise ValueError(f"Unfinished Harbor stage: {stage}")
    reward = scores((result.get("verifier_result") or {}).get("rewards"))
    raw = inside(folder, "verifier/reward.json")
    if scores(json.loads(raw.read_bytes())) != reward:
        raise ValueError("The verifier and Harbor disagree about the reward")
    manifest = inside(folder, "artifacts/manifest.json")
    items = json.loads(manifest.read_bytes())
    if not isinstance(items, list):
        raise TypeError("Invalid collection manifest")
    collected = set()
    hashes = {
        p.relative_to(out).as_posix(): file_hash(p) for p in (path, manifest, raw)
    }
    for entry in items:
        if not isinstance(entry, dict) or entry.get("status") != "ok":
            raise ValueError("Artifact collection failed")
        dest = folder / entry["destination"]
        if (
            not dest.is_relative_to(folder / "artifacts")
            or dest.resolve() != dest
            or not dest.exists()
        ):
            raise ValueError("Missing or unsafe collected artifact")
        if entry.get("type") == "file":
            if not dest.is_file():
                raise ValueError("Expected a regular submission file")
            hashes[dest.relative_to(out).as_posix()] = file_hash(dest)
        elif entry.get("type") != "directory" or not dest.is_dir():
            raise ValueError("Unexpected collection entry type")
        collected.add((entry.get("service") or "main", entry["source"]))
    for artifact in task_config.get("artifacts", []):
        name = artifact if isinstance(artifact, str) else artifact["source"]
        service = (
            "main" if isinstance(artifact, str) else (artifact.get("service") or "main")
        )
        if (service, name) not in collected:
            raise ValueError(f"Missing declared artifact {name}")
    usage = result.get("agent_result") or {}
    trajectory = folder / "agent/trajectory.json"
    if agent != "oracle" and trajectory.exists():
        verified = inside(folder, "agent/trajectory.json")
        hashes[verified.relative_to(out).as_posix()] = file_hash(verified)
    return {
        "trial": result["trial_name"],
        "tokens": {
            key: usage[key]
            for key in ("n_input_tokens", "n_output_tokens", "n_cache_tokens")
            if usage.get(key) is not None
        },
        "result": path.relative_to(out).as_posix(),
        "agent_version": result["agent_info"].get("version"),
        "verifier_mode": result.get("verifier_environment_mode"),
        "reward": reward,
        "manifest": manifest.relative_to(out).as_posix(),
        "files": hashes,
    }


def prepare(source, out, script, pin):
    target = out / "task"
    for p in source.rglob("*"):
        if p.is_symlink() and (
            not p.resolve().is_relative_to(source)
            or p.is_dir()
            or os.path.isabs(os.readlink(p))
        ):
            raise ValueError("Use self-contained tasks with relative file links only")
    shutil.copytree(source, target, symlinks=True)
    if digest(target) != pin:
        raise ValueError("Snapshot changed while copying")
    if script is not None:
        if not script.is_file() or script.is_symlink():
            raise ValueError(
                "Provide a regular shell script for the example submission"
            )
        shutil.rmtree(target / "solution")
        (target / "solution").mkdir()
        solve = target / "solution/solve.sh"
        shutil.copyfile(script, solve)
        solve.chmod(0o755)
    return target


def run(
    task,
    version,
    run_id,
    *,
    agent="oracle",
    model=None,
    effort="",
    script=None,
    expected=None,
    reason=None,
):
    if not plain(run_id):
        raise ValueError("Use a plain run ID")
    version = version.removeprefix("v")
    is_trial = agent != "oracle"
    if is_trial:
        if agent not in AGENTS or not model or script or expected or reason:
            raise ValueError("A trial requires a supported agent and model")
        if effort and agent != "codex":
            raise ValueError("The effort option is for Codex")
    else:
        scores(expected)
        if expected.get("valid") not in (0, 1):
            raise ValueError("Specify expected validity")
        if expected["valid"] == 0 and not (script and reason and reason.strip()):
            raise ValueError(
                "An invalid example needs a script and the expected rejection reason"
            )
    source = task.frozen(version)
    assessment = Assessment(task)
    if is_trial:
        gate = assessment.gate("trial", version)
        if not gate["allowed"]:
            raise ValueError("\n".join(item.message for item in gate["reasons"]))
    pin = assessment.history.pins.get(version, {}).get("sha256")
    if not pin or digest(source) != pin:
        raise ValueError("Freeze the task and restore any changed files before running")
    base = task.root / "evidence"
    if base.is_symlink():
        raise ValueError("Evidence directory must be local to the workspace")
    out = base / run_id
    out.mkdir(mode=0o700, parents=True)
    summary = {
        "id": run_id,
        "version": version,
        "task": task.name,
        "sha256": pin,
        "kind": "trial" if is_trial else ("script" if script else "reference"),
        "agent": agent,
        "model": model,
        "effort": effort,
        "started": clock(),
        "status": "incomplete",
    }
    begun = False
    log = out / "harbor.log"

    def save():
        atomic(
            out / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )

    save()
    try:
        summary["tools"] = tools()
        target = prepare(source, out, script, pin)
        summary["executed_sha256"] = digest(target)
        if not is_trial:
            summary.update(expected=expected, reason=reason)
        cmd = [
            "harbor",
            "run",
            "-p",
            str(target),
            "-e",
            "docker",
            "-a",
            agent,
            "-n",
            "1",
            "-r",
            "0",
            "--jobs-dir",
            str(out / "jobs"),
            "--job-name",
            "run",
            "--enable-verification",
        ]
        if is_trial:
            cmd.extend(["-m", model])
            if effort:
                cmd.extend(["--ak", "reasoning_effort=" + effort])
            gate = trials.begin(
                task,
                version,
                run_id,
                str(out.relative_to(task.root)),
                agent,
                model,
                effort,
            )
            if not gate["allowed"]:
                raise ValueError("Trial gate changed. Recheck status.")
            begun = True
        save()
        with log.open("wb") as stream:
            process = subprocess.run(
                cmd,
                cwd=out,
                env={**os.environ, "HARBOR_TELEMETRY": "0"},
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        summary["exit_code"] = process.returncode
        if process.returncode:
            raise ValueError("Harbor command failed")
        if digest(source) != pin or digest(target) != summary["executed_sha256"]:
            raise ValueError("Files changed during execution")
        summary.update(inspect_result(out, target, agent, model))
        if is_trial:
            trials.finish(task, run_id, summary["reward"])
            begun = False
        else:
            if any(summary["reward"].get(k) != v for k, v in expected.items()):
                raise ValueError("Unexpected scores")
            if reason:
                stdout = inside(
                    out,
                    str(Path(summary["result"]).parent / "verifier/test-stdout.txt"),
                )
                if reason not in stdout.read_text():
                    raise ValueError("Unexpected verifier explanation")
        summary["status"] = "scored" if is_trial else "matched"
    except (
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        OverflowError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        summary["error"] = str(error)
        raise ValueError(f"{error}. Inspect {out}") from error
    finally:
        summary["finished"] = clock()
        try:
            save()
        finally:
            if begun:
                trials.finish(task, run_id, {}, False)
    return out / "summary.json"
