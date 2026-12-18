"""Local evidence from externally executed trial runs. No agent is launched."""

from .gates import Assessment
from .storage import clock, instant, read, require, text


def begin(task, version, id, dump, agent, model, effort, at=None):
    version = version.removeprefix("v")
    for item in (id, dump, agent, model):
        require(text(item), "R6.8", "Supply run ID, evidence location, agent and model")
    gate = Assessment(task).gate("trial", version)
    if not gate["allowed"]:
        return gate
    # Check again at handoff. The caller starts external work only on success.
    with task.locked():
        assessment = Assessment(task)
        gate = assessment.gate("trial", version)
        if gate["allowed"]:
            at = at or clock()
            instant(at)
            require(
                version in assessment.history.pins, "R6.7", "Freeze this version first"
            )
            row = {
                "id": id,
                "version": version,
                "at": at,
                "dump": dump,
                "agent": agent,
                "model": model,
                "effort": effort,
                "ran_through": False,
            }
            task.append_locked("runs", row, unique=("id", "R6.8"))
    return gate


def finish(task, id, reward, ran_through=True):
    with task.locked():
        runs = [r for r in read(task.record).get("runs", []) if r.get("id") == id]
        require(
            len(runs) == 1
            and runs[0].get("ran_through") is False
            and "reward" not in runs[0]
            and "evaluation" not in runs[0],
            "R6.8",
            "Expected an open trial run",
        )
        require(
            isinstance(reward, dict)
            and all(type(v) in (int, float, bool) for v in reward.values()),
            "R6.8",
            "Use a JSON object of numerical results",
        )
        require(
            bool(reward) == ran_through, "R6.8", "Record scores for completed runs only"
        )
        row = {k: runs[0][k] for k in ("id", "version", "at", "dump")}
        row.update(ran_through=ran_through, reward=reward)
        task.append_locked("runs", row)
        return row
