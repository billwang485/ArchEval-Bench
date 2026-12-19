"""Local task files, immutable snapshots and append-only TOML records."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RULES = "1.41.0"
PRE = ("information", "objectivity", "environment", "reward-hacking")
CHECKS = (*PRE, "post-run", "trial-verdict", "release")
HUMAN = {"plan", "trial-verdict", "release"}
JUDGES = ("human", "self", "subagent")
RESULTS = ("pass", "fail", "accepted")


@dataclass(frozen=True)
class Issue:
    rule: str
    message: str
    cause: str | None = None


class Refused(ValueError):
    def __init__(self, *issues):
        self.issues = issues
        super().__init__("\n".join(i.message for i in issues))


def require(condition, rule, message):
    if not condition:
        raise Refused(Issue(rule, message))


def text(value):
    return value.strip() if isinstance(value, str) else ""


def plain(value):
    return bool(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", value) and ".." not in value
    )


def version_key(version):
    return tuple(
        (0, int(p)) if p.isdecimal() else (1, p) for p in re.split(r"[.+-]", version)
    )


def instant(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Missing ISO timestamp")
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError(f"Missing UTC offset in {value}")
    return result


def clock():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def encode(value):
    if isinstance(value, dict):
        return (
            "{ "
            + ", ".join(f"{encode(k)} = {encode(v)}" for k, v in value.items())
            + " }"
        )
    if isinstance(value, list):
        return "[" + ", ".join(encode(x) for x in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace(
        "\x7f", "\\u007f"
    )


def fields(row):
    return "".join(f"{k} = {encode(v)}\n" for k, v in row.items() if v is not None)


def block(table, row):
    return f"\n[[{table}]]\n" + fields(row)


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(content.encode())
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(folder, entries=None):
    """Hash direct files before descending into each sorted child directory."""
    if not folder.is_dir():
        raise ValueError(f"Missing directory {folder}")
    total = hashlib.sha256()

    def fail(error):
        raise error

    for base, dirs, files in os.walk(folder, onerror=fail):
        dirs[:] = sorted(
            d for d in dirs if d != "__pycache__" and not (Path(base) / d).is_symlink()
        )
        for name in sorted(files):
            path = Path(base) / name
            if path.suffix.lower() in (".pyc", ".pyo"):
                continue
            rel = path.relative_to(folder).as_posix()
            if path.is_symlink():
                target = os.readlink(path)
                total.update(f"L\0{rel}\0{target}\0".encode())
                item = f"L {rel} -> {target}"
            else:
                if not path.is_file():
                    raise ValueError(f"Unsupported file {path}")
                flag = int(os.access(path, os.X_OK))
                sha = file_hash(path)
                total.update(f"F\0{rel}\0{flag}\0".encode() + bytes.fromhex(sha))
                item = f"F {rel} x={flag} sha256={sha}"
            if entries is not None:
                entries.append(item)
    return total.hexdigest()


def selection(source):
    if not any((p / ".git").exists() for p in (source, *source.parents)):
        return None

    def names(*args):
        cmd = ["git", "ls-files", "-z", *args, "--", "."]
        result = subprocess.run(cmd, cwd=source, capture_output=True, check=True)
        return [os.fsdecode(x) for x in result.stdout.split(b"\0") if x]

    tracked = names()
    if not tracked:
        return None
    other = names("--others", "--exclude-standard")
    require(
        not other,
        "R5.2",
        "Track or ignore these files before freezing: " + ", ".join(other[:20]),
    )
    return {part for f in tracked for part in (Path(f), *Path(f).parents)}


def references(folder):
    cfg = folder / "task.toml"
    if not cfg.exists():
        return []
    rows = read(cfg).get("metadata", {}).get("archeval", {}).get("reference_levels", [])
    if not isinstance(rows, list) or any(
        not isinstance(x, dict) or type(x.get("level")) is not int for x in rows
    ):
        raise ValueError("Expected integer reference levels")
    return [x["level"] for x in rows]


class Task:
    def __init__(self, root, name, framework=RULES):
        require(plain(name), "R1.8", "Expected a plain task name")
        self.name = name
        self.root = Path(root).resolve()
        self.framework = framework
        self.state = self.root / ".state"
        self.record = self.state / "records" / f"{name}.toml"
        self.folder = self.root / "tasks" / name
        self.latest = self.folder / "latest"
        self.working = self.folder / "working"
        self.reviews = self.state / "checks" / name
        for path in (self.record, self.reviews, self.latest, self.working):
            if path.resolve() != path:
                raise ValueError(f"Unexpected symbolic link in {path}")

    def frozen(self, version):
        require(plain(version), "R1.8", "Expected a plain version")
        path = self.working / f"v{version}"
        if path.is_symlink():
            raise ValueError("A frozen version cannot be a symlink")
        return path

    def config(self):
        path = self.root / "archeval.toml"
        levels = read(path).get("checkpoints", {}) if path.exists() else {}
        require(isinstance(levels, dict), "R3.5", "Expected a checkpoints table")
        for check, level in levels.items():
            require(
                check in ("plan", *CHECKS) and level in ("human", "ai"),
                "R3.5",
                f"Invalid checkpoint setting for {check}",
            )
            require(
                check not in HUMAN or level == "human",
                "R3.5",
                f"{check} requires a human",
            )
        return levels

    @contextmanager
    def locked(self):
        with self.record.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def append(self, table, row, *, unique=None):
        with self.locked():
            self.append_locked(table, row, unique=unique)

    def append_locked(self, table, row, *, unique=None):
        """Caller holds the record lock across any read-modify-write checks."""
        old = self.record.read_text(encoding="utf-8")
        if unique:
            key, rule = unique
            require(
                all(x.get(key) != row[key] for x in tomllib.loads(old).get(table, [])),
                rule,
                f"Already recorded {row[key]}",
            )
        updated = old + block(table, row)
        tomllib.loads(updated)
        atomic(self.record, updated)

    def require_frozen(self, version):
        pins = read(self.record).get("versions", [])
        require(
            any(
                text(r.get("version")).removeprefix("v") == version
                and text(r.get("sha256"))
                for r in pins
            ),
            "R6.7",
            f"Freeze v{version} before recording evidence",
        )

    def freeze(self, now=None, static_checks=None):
        require(self.record.is_file(), "R5.1", "Missing task record")
        if static_checks is None:
            required = (
                "task.toml",
                "instruction.md",
                "tests/test.sh",
                "solution/solve.sh",
            )
            require(
                self.latest.is_dir()
                and (self.latest / "environment").is_dir()
                and all((self.latest / f).is_file() for f in required),
                "R5.1",
                "Incomplete task layout in latest/",
            )
            references(self.latest)
        else:
            failed = [
                c["name"]
                for c in static_checks
                if c["name"] != "citation" and c["status"] in ("fail", "fault")
            ]
            require(not failed, "R5.1", "Failed static checks: " + ", ".join(failed))
        version = str(
            read(self.latest / "task.toml").get("task", {}).get("version", "")
        )
        dest = self.frozen(version)
        require(
            not dest.exists(),
            "R5.1",
            f"{version} is already frozen. Increment the version in task.toml",
        )
        keep = selection(self.latest)

        def ignore(base, names):
            return [
                name
                for name in names
                if name in ("__pycache__", ".pytest_cache")
                or (
                    keep is not None
                    and (Path(base) / name).relative_to(self.latest) not in keep
                )
            ]

        self.working.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.working) as tmp:
            stage = Path(tmp) / "snapshot"
            shutil.copytree(self.latest, stage, symlinks=True, ignore=ignore)
            if static_checks is None:
                require(
                    (stage / "environment").is_dir()
                    and all(
                        (stage / f).is_file() and (stage / f).stat().st_size
                        for f in required
                    ),
                    "R5.1",
                    "Required files missing or empty in snapshot",
                )
                references(stage)
            require((stage / "task.toml").is_file(), "R5.1", "Snapshot lacks task.toml")
            row = {
                "version": version,
                "sha256": digest(stage),
                "at": now or clock(),
                "framework": self.framework,
            }
            with self.locked():
                updated = self.record.read_text(encoding="utf-8") + block(
                    "versions", row
                )
                tomllib.loads(updated)
                require(not dest.exists(), "R5.1", "Version already exists")
                stage.rename(dest)
                try:
                    atomic(self.record, updated)
                except BaseException:
                    dest.rename(stage)
                    raise
        return row
