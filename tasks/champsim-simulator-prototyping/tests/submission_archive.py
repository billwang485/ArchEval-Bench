"""Bounded extraction of untrusted submission/build archives; no tar extraction API."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import tarfile

MAX_BYTES = 2 * 1024**3
MAX_ENTRIES = 10000
MAX_PATH_BYTES = 1024
MAX_ARCHIVE_BYTES = MAX_BYTES + 32 * 1024**2
# The collector's receipt (collection.json) lists each of at most MAX_ENTRIES entries by its path of
# at most MAX_PATH_BYTES UTF-8 bytes, which JSON escapes to at most 6 bytes per byte (\u00XX), and
# a file's size, sha256 and mode in under 512 bytes more: under 64 MiB in all. Both the collector
# and the verifier apply this bound, with a margin of 2.
MAX_RECEIPT_BYTES = 2 * MAX_ENTRIES * (6 * MAX_PATH_BYTES + 512) + 1024**2


def check_headers(source, max_bytes, max_entries):
    """Reject extended-header bombs before tarfile can allocate their metadata."""
    headers, entries, total, extension_pending = 0, 0, 0, False
    with source.open("rb") as stream:
        while header := stream.read(512):
            if len(header) != 512:
                raise ValueError("Truncated archive header")
            if header == bytes(512):
                if extension_pending:
                    raise ValueError("Archive ends inside an extended-header chain")
                while block := stream.read(1024 * 1024):
                    if any(block):
                        raise ValueError("Nonzero archive data follows its end marker")
                return
            headers += 1
            if headers > 2 * (max_entries + 1):
                raise ValueError("Too many archive headers")
            member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            if member.size < 0:
                raise ValueError("Negative archive payload")
            if member.type in (tarfile.XHDTYPE, tarfile.GNUTYPE_LONGNAME):
                if extension_pending:
                    raise ValueError("Chained extended archive metadata is unsupported")
                extension_pending = True
                if not 0 < member.size <= 2048:
                    raise ValueError("Extended archive metadata exceeds its limit")
                payload = stream.read(member.size)
                if len(payload) != member.size:
                    raise ValueError("Truncated extended metadata")
                if member.type == tarfile.XHDTYPE:
                    cursor, keys = 0, set()
                    while cursor < len(payload):
                        space = payload.find(b" ", cursor)
                        if space < cursor or space - cursor > 8:
                            raise ValueError("Malformed extended metadata")
                        length = int(payload[cursor:space])
                        end = cursor + length
                        if length <= space - cursor + 2 or end > len(payload) or payload[end-1:end] != b"\n":
                            raise ValueError("Malformed extended metadata length")
                        key, sep, value = payload[space+1:end-1].partition(b"=")
                        # tarfile appends "/" to a directory name; the path limit, as in
                        # unpack() and the collector, counts the path without it.
                        if not sep or key != b"path" or key in keys or len(value.rstrip(b"/")) > MAX_PATH_BYTES:
                            raise ValueError("Unsupported extended archive metadata")
                        value.decode("utf-8", "strict")
                        keys.add(key)
                        cursor = end
                elif not payload.endswith(b"\0"):
                    raise ValueError("Unterminated long archive filename")
                stream.seek((-member.size) % 512, os.SEEK_CUR)
            elif member.isdir() or member.isreg():
                extension_pending = False
                entries += 1
                total += member.size
                if entries > max_entries + 1 or total > max_bytes or member.isdir() and member.size:
                    raise ValueError("Archive payload/count limit exceeded")
                stream.seek((member.size + 511) // 512 * 512, os.SEEK_CUR)
            else:
                raise ValueError("Unsupported archive header type")
    raise ValueError("Archive has no complete end marker")


def unpack(source, destination, required, max_bytes=MAX_BYTES, max_entries=MAX_ENTRIES):
    if source.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Submission archive exceeds its byte limit")
    check_headers(source, max_bytes, max_entries)
    destination.mkdir(mode=0o755, parents=False, exist_ok=False)
    names, files, total, headers = set(), [], 0, 0
    with tarfile.open(source, "r:") as archive:
        for member in archive:
            headers += 1
            if headers > max_entries + 1:
                raise ValueError("Archive header limit exceeded")
            path = PurePosixPath(member.name)
            if member.isdir() and str(path) == ".":
                if "." in names:
                    raise ValueError("Duplicate archive root entry")
                names.add(".")
                continue
            if (path.is_absolute() or ".." in path.parts or not path.parts or len(path.parts) > 33
                    or len(str(path).encode("utf-8")) > MAX_PATH_BYTES or str(path) in names
                    or any("\0" in part or len(part.encode("utf-8")) > 255 for part in path.parts)):
                raise ValueError("Unsafe, duplicate or excessive archive path")
            names.add(str(path))
            if len(names - {"."}) > max_entries or member.size < 0:
                raise ValueError("Archive entry limit exceeded")
            if not member.isdir() and not member.isreg() or member.issparse():
                raise ValueError("Only ordinary files and directories are accepted")
            target = destination.joinpath(*path.parts)
            # No links are ever created, and the destination is inaccessible to
            # a running candidate. Parents therefore cannot redirect extraction.
            if not target.parent.is_dir():
                raise ValueError("Archive parent directories require preceding explicit entries")
            if member.isdir():
                if member.size:
                    raise ValueError("Directory has a payload")
                target.mkdir(exist_ok=False)
                target.chmod(0o755)
                continue
            if total + member.size > max_bytes:
                raise ValueError("Archive decoded byte limit exceeded")
            stream = archive.extractfile(member)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            digest, count = hashlib.sha256(), 0
            with os.fdopen(fd, "wb") as output, stream:
                while chunk := stream.read(1024 * 1024):
                    count += len(chunk)
                    if count > member.size:
                        raise ValueError("Archive member grew beyond its size")
                    digest.update(chunk)
                    output.write(chunk)
            if count != member.size:
                raise ValueError("Truncated archive member")
            target.chmod(0o555 if member.mode & 0o111 else 0o444)
            total += count
            files.append({"path": str(path), "bytes": count, "sha256": digest.hexdigest()})
    if required not in {f["path"] for f in files}:
        raise ValueError("Archive lacks required top-level file: " + required)
    return {"files": files, "bytes": total, "entries": len(names)}
