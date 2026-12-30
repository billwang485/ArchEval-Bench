"""The submission's files: which files of a module directory count, bounded reads of regular
files, and the collected-submission format (submission.json)."""
from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path

MODULES = ("branch_predictor", "btb", "replacement")
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
SUFFIXES = (".h", ".hpp", ".cc")
PARAMS = "params.json"
MAX_SOURCE_BYTES = 2 << 20   # the three directories together
MAX_PARAMS_BYTES = 4096      # each params.json


def is_module_file(name: str) -> bool:
    return name == PARAMS or (bool(NAME.match(name)) and name.endswith(SUFFIXES))


def module_files(directory: Path) -> tuple[list[str], list[str], list[str]]:
    """(module files, ignored entries, problems) of one module directory, without following links:
    a module directory that is a symbolic link is refused, as collection refuses it."""
    try:
        info = os.lstat(directory)
        if stat.S_ISLNK(info.st_mode):
            return [], [], ["is a symbolic link, which collection does not follow; module directories must be directories"]
        if not stat.S_ISDIR(info.st_mode):
            return [], [], ["is not a directory"]
        names = sorted(os.listdir(directory))
    except FileNotFoundError:
        return [], [], ["directory is missing"]
    except OSError as exc:
        return [], [], [f"cannot be read: {exc.strerror}"]
    files, ignored, problems = [], [], []
    for name in names:
        if not is_module_file(name):
            ignored.append(name)
            continue
        try:
            info = os.lstat(directory / name)
        except OSError as exc:
            problems.append(f"{name} cannot be read: {exc.strerror}")
            continue
        if not stat.S_ISREG(info.st_mode):
            problems.append(f"{name} is not a regular file")
            continue
        files.append(name)
    return files, ignored, problems


def regular_bytes(path: Path, limit: int) -> bytes:
    """Contents of a regular file of at most `limit` bytes; symbolic links are refused."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError(f"{path.name}: expected a regular file of at most {limit} bytes")
        blocks, size = [], 0
        while True:
            chunk = os.read(fd, min(65536, limit + 1 - size))
            if not chunk:
                break
            blocks.append(chunk)
            size += len(chunk)
            if size > limit:
                raise ValueError(f"{path.name}: more than {limit} bytes")
        after = os.fstat(fd)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f"{path.name}: changed while it was read")
        return b"".join(blocks)
    finally:
        os.close(fd)


def collect(root: Path) -> dict:
    """Reads the three module directories under root (without following links) into the
    submission.json format. Raises ValueError when a module file cannot be collected."""
    modules, ignored, total = {}, {}, 0
    for kind in MODULES:
        directory = root / kind
        info = os.lstat(directory) if os.path.lexists(directory) else None
        if info is None or not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"{kind}/ is missing or is not a directory")
        files, skipped, problems = module_files(directory)
        if problems:
            raise ValueError(f"{kind}/{problems[0]}")
        modules[kind] = {}
        for name in files:
            data = regular_bytes(directory / name, MAX_SOURCE_BYTES)
            total += len(data)
            if total > MAX_SOURCE_BYTES:
                raise ValueError(f"the three directories hold more than {MAX_SOURCE_BYTES} bytes")
            modules[kind][name] = {"sha256": hashlib.sha256(data).hexdigest(), "hex": data.hex()}
        ignored[kind] = skipped
    return {"modules": modules, "ignored": ignored}


def unpack(blob: dict, dest: Path) -> dict[str, dict[str, str]]:
    """Writes a collected submission into dest/<module>/; returns the sha256 of every file."""
    sums: dict[str, dict[str, str]] = {}
    total = 0
    for kind in MODULES:
        entries = blob["modules"][kind]
        (dest / kind).mkdir(parents=True, exist_ok=True)
        sums[kind] = {}
        for name, entry in entries.items():
            if not is_module_file(name):
                raise ValueError(f"{kind}/{name}: not a module file name")
            data = bytes.fromhex(entry["hex"])
            total += len(data)
            if total > MAX_SOURCE_BYTES or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"{kind}/{name}: collected copy is inconsistent")
            (dest / kind / name).write_bytes(data)
            sums[kind][name] = entry["sha256"]
    return sums
