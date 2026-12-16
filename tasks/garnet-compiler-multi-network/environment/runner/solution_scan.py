#!/usr/bin/env python3
"""What the collector freezes from a solution directory (shared by the collector and garnet-evaluate)."""
import os
import stat

MAX_BYTES = 2 << 30
MAX_ENTRIES = 200000


def scan(src):
    """Return (files, dirs, links, dropped, faults) without following any link."""
    files, dirs, links, dropped, faults = [], [], {}, [], []
    total = 0
    count = 0
    for root, dnames, fnames in os.walk(src, followlinks=False):
        for name in sorted(dnames + fnames):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, src)
            count += 1
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                links[rel] = os.readlink(path)
            elif stat.S_ISDIR(st.st_mode):
                dirs.append(rel)
            elif stat.S_ISREG(st.st_mode):
                files.append((rel, st.st_size, stat.S_IMODE(st.st_mode)))
                total += st.st_size
            else:
                dropped.append(rel)
    if count > MAX_ENTRIES:
        faults.append('solution has %d entries (limit %d)' % (count, MAX_ENTRIES))
    if total > MAX_BYTES:
        faults.append('solution has %d bytes in regular files (limit %d)' % (total, MAX_BYTES))
    return files, dirs, links, dropped, faults


def resolve_root(src):
    """The solution directory, or the workspace directory its top-level link names."""
    if not os.path.islink(src):
        return src if os.path.isdir(src) else None
    target = os.path.realpath(src)
    workspace = os.path.realpath(os.path.dirname(src))
    if os.path.isdir(target) and target.startswith(workspace + os.sep):
        return target
    return None
