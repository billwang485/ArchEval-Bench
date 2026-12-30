"""Shared config-and-weights contract; no submitted code is imported or executed.

Collector: freeze_submission(source_dir, new_destination) -> manifest.
Verifier: verify_frozen_submission(destination) -> validated submission.
Pure validation: parse_submission(JSON bytes/text), validate_submission(object).

Call from a trusted environment where model_contract resolves to the canonical
module. The collector must run as a different UID from the submitter. Destination
parents (and their ancestors) must be controlled by the trusted caller; the direct
parent must be caller-owned and private. A new destination is required: existing
artifacts are never replaced. Failed freezes retain partial evidence without a
manifest and must not be evaluated. Tensor contents and measured nondominance are
checked later by the evaluator, not by this transport/schema contract.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

SCHEMA_VERSION = "2.0"
MIN_POINTS = 2
MAX_POINTS = 3
MAX_SUBMISSION_BYTES = 262_144
MAX_WEIGHTS_BYTES = 536_870_912
MAX_MANIFEST_BYTES = 262_144
_CHUNK = 1024 * 1024
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z", re.ASCII)


class SubmissionError(ValueError):
    """Invalid schema, unsafe artifact, or failed frozen-file integrity check."""


def _basename(value: Any, *, weights: bool = False) -> str:
    if (type(value) is not str or not _NAME.fullmatch(value) or ".." in value
            or (weights and not value.endswith(".safetensors"))):
        raise SubmissionError("expected safe basename" + (" ending in .safetensors" if weights else ""))
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise SubmissionError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise SubmissionError(f"nonfinite JSON constant: {value}")


def _json(data: bytes | str, maximum: int) -> Any:
    if type(data) not in (bytes, str):
        raise SubmissionError("JSON input must be bytes or text")
    try:
        encoded = data.encode("utf-8") if type(data) is str else data
        if not 0 < len(encoded) <= maximum:
            raise SubmissionError("JSON size outside limit")
        return json.loads(encoded.decode("utf-8"), object_pairs_hook=_object,
                          parse_constant=_reject_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise SubmissionError(f"invalid JSON: {exc}") from exc


def validate_submission(value: Any) -> dict:
    """Return a detached canonical submission, requiring 2..3 distinct designs.

    Design identity covers the complete normalized config, including hardware.
    Unique weight filenames are required; tensor compatibility is checked later.
    """
    from model_contract import validate_design

    if type(value) is not dict or set(value) != {"schema_version", "points"}:
        raise SubmissionError("submission fields differ from schema")
    if type(value["schema_version"]) is not str or value["schema_version"] != SCHEMA_VERSION:
        raise SubmissionError("schema_version must be '2.0'")
    points = value["points"]
    if type(points) is not list or not MIN_POINTS <= len(points) <= MAX_POINTS:
        raise SubmissionError("points must contain 2..3 entries")
    ids, weights, designs = set(), set(), set()
    clean = []
    for point in points:
        if type(point) is not dict or set(point) != {"id", "design", "weights"}:
            raise SubmissionError("point fields differ from schema")
        name = _basename(point["id"])
        weight = _basename(point["weights"], weights=True)
        try:
            design = validate_design(point["design"])
            identity = _canonical(design)
        except (ValueError, TypeError, RecursionError) as exc:
            raise SubmissionError(f"invalid design for {name}: {exc}") from exc
        if name in ids or weight in weights or identity in designs:
            raise SubmissionError("duplicate point id, weights filename, or design")
        ids.add(name)
        weights.add(weight)
        designs.add(identity)
        clean.append({"id": name, "design": design, "weights": weight})
    return {"schema_version": SCHEMA_VERSION, "points": clean}


def parse_submission(data: bytes | str) -> dict:
    """Parse strict UTF-8 JSON, rejecting duplicate keys and nonfinite numbers."""
    return validate_submission(_json(data, MAX_SUBMISSION_BYTES))


@contextmanager
def _directory(path):
    """Pin every directory component with O_NOFOLLOW, including ancestors."""
    parts = Path(os.fspath(path)).parts
    if ".." in parts:
        raise SubmissionError("unsafe directory path")
    fd = os.open("/" if os.path.isabs(path) else ".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts:
            if part in ("/", "."):
                continue
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd
    except OSError as exc:
        raise SubmissionError(f"unsafe or unavailable directory: {exc}") from exc
    finally:
        os.close(fd)


def _private(fd: int) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise SubmissionError("protected directory must be caller-owned and private")


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_uid,
            info.st_gid, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_file(directory: int, name: str, maximum: int, *, output=None,
               protected: bool = False, capture: bool = False) -> tuple[dict, bytes]:
    """Read at most maximum+1 bytes; check the opened inode before and after."""
    _basename(name)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as source:
            before = os.fstat(source.fileno())
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or not 0 < before.st_size <= maximum):
                raise SubmissionError(f"unsafe file: {name}")
            if protected and (before.st_uid != os.geteuid()
                              or stat.S_IMODE(before.st_mode) != 0o400):
                raise SubmissionError(f"unprotected frozen file: {name}")
            digest = hashlib.sha256()
            size = 0
            chunks = []
            while True:
                chunk = source.read(min(_CHUNK, maximum + 1 - size))
                if not chunk:
                    break
                size += len(chunk)
                if size > maximum:
                    raise SubmissionError(f"file exceeds limit: {name}")
                digest.update(chunk)
                if output is not None:
                    output.write(chunk)
                if capture:
                    chunks.append(chunk)
            after = os.fstat(source.fileno())
            named = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if (_identity(before) != _identity(after) or _identity(after) != _identity(named)
                    or size != before.st_size):
                raise SubmissionError(f"file changed while reading: {name}")
            return {"sha256": digest.hexdigest(), "size_bytes": size}, b"".join(chunks)
    except OSError as exc:
        raise SubmissionError(f"unsafe or unavailable file {name}: {exc}") from exc


@contextmanager
def _new_file(directory: int, name: str):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as output:
        yield output
        output.flush()
        os.fchmod(output.fileno(), 0o400)
        os.fsync(output.fileno())


def load_submission(source_dir) -> dict:
    """Safely load submission.json from a pinned directory without freezing."""
    with _directory(source_dir) as source:
        _, data = _read_file(source, "submission.json", MAX_SUBMISSION_BYTES, capture=True)
    return parse_submission(data)


def freeze_submission(source_dir, destination) -> dict:
    """Freeze JSON and referenced weights in a new protected directory.

    Return/write manifest.json with schema_version and files mapping basenames to
    sha256/size_bytes. JSON bytes are preserved exactly. The manifest is written
    last as the completion marker. Ignore all other source files. No tensor loads,
    training, or measured Pareto checks happen here.
    """
    destination = Path(destination)
    _basename(destination.name)
    with _directory(source_dir) as source, _directory(destination.parent) as parent:
        _private(parent)
        os.mkdir(destination.name, mode=0o700, dir_fd=parent)
        frozen = os.open(destination.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=parent)
        try:
            os.fchmod(frozen, 0o700)
            files = {}
            with _new_file(frozen, "submission.json") as output:
                files["submission.json"], data = _read_file(
                    source, "submission.json", MAX_SUBMISSION_BYTES, output=output, capture=True)
            submission = parse_submission(data)
            for point in submission["points"]:
                name = point["weights"]
                with _new_file(frozen, name) as output:
                    files[name], _ = _read_file(source, name, MAX_WEIGHTS_BYTES, output=output)
            manifest = {"schema_version": SCHEMA_VERSION, "files": files}
            with _new_file(frozen, "manifest.json") as output:
                output.write(_canonical(manifest) + b"\n")
            os.fsync(frozen)
            os.fsync(parent)
            return manifest
        finally:
            os.close(frozen)


def verify_frozen_submission(directory) -> dict:
    """Revalidate protected JSON and all hashes; return normalized submission.

    A hash manifest is integrity evidence within trusted storage, not a signature.
    The evaluator must use these frozen weights under the same protection.
    """
    with _directory(directory) as frozen:
        _private(frozen)
        _, data = _read_file(frozen, "manifest.json", MAX_MANIFEST_BYTES,
                             protected=True, capture=True)
        manifest = _json(data, MAX_MANIFEST_BYTES)
        if (type(manifest) is not dict or set(manifest) != {"schema_version", "files"}
                or manifest["schema_version"] != SCHEMA_VERSION
                or type(manifest["files"]) is not dict):
            raise SubmissionError("invalid manifest schema")
        entry, data = _read_file(frozen, "submission.json", MAX_SUBMISSION_BYTES,
                                 protected=True, capture=True)
        submission = parse_submission(data)
        names = {"submission.json"} | {p["weights"] for p in submission["points"]}
        if set(manifest["files"]) != names or set(os.listdir(frozen)) != names | {"manifest.json"}:
            raise SubmissionError("manifest file set differs")
        for name in names:
            expected = manifest["files"][name]
            if (type(expected) is not dict or set(expected) != {"sha256", "size_bytes"}
                    or type(expected["size_bytes"]) is not int
                    or type(expected["sha256"]) is not str
                    or not re.fullmatch(r"[0-9a-f]{64}", expected["sha256"])):
                raise SubmissionError("invalid manifest file entry")
            actual = entry if name == "submission.json" else _read_file(
                frozen, name, MAX_WEIGHTS_BYTES, protected=True)[0]
            if actual != expected:
                raise SubmissionError(f"frozen file hash/size differs: {name}")
        return submission
