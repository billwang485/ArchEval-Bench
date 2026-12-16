#!/usr/bin/env python3
"""Prune a pinned historical clone to the exact agent accuracy source closure.

Run in the same Docker RUN as clone/checkout, before committing an image layer:
    python /opt/evaluation/prune_agent_mnsim.py /work/runtimes/mnsim

Standalone standard library only. No upstream execution, network, caller manifest,
or source rewriting. Verifies the complete historical Python inventory and base
INI before any deletion. Removes Git history, bytecode, binaries, docs, models,
training/data helpers and all nonallowlisted files. Removes whole-network
mapping/latency/area/energy modules; Device/Crossbar/ADC/DAC remain because the
accuracy path imports them.

Inventory generated from verified 7642c52c80c26a8e02a665dca9ada2db1a15d220.
Weight_update imports interface and Crossbar; Crossbar imports Device; network
imports quantize. ADC/DAC provide shared configuration precision resolution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

HISTORICAL_COMMIT = "7642c52c80c26a8e02a665dca9ada2db1a15d220"
FULL_SOURCE_SHA256 = "5c6acef85ff637c8bc0adfb8b1410a094d8541e334e61c76c74a585bc2fb2e6f"
SUBSET_SOURCE_SHA256 = "4495c44ef9b06e80e88061e2e9601aa7a7dfe4c899484ff8ad4a78ef1f0793fd"
SIMCONFIG_SHA256 = "bf8ab288333e9da183f843053c4d0ab50bc7142a80f2647e4289a0f77e838700"
ACCURACY_SOURCE_INVENTORY = (
    ('MNSIM/Accuracy_Model/Weight_update.py', 'b6dbcf4ef44e23383169bd5828e0fcc390d4f526'),
    ('MNSIM/Accuracy_Model/__init__.py', 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'),
    ('MNSIM/Hardware_Model/ADC.py', '01e2fc9205d12e5598436b096b4ad6f4323677b0'),
    ('MNSIM/Hardware_Model/Crossbar.py', 'fdb3a810662781937fa5dfad8ed2eb89cb620a55'),
    ('MNSIM/Hardware_Model/DAC.py', 'de75109643b667550298364462262b09f7f4f545'),
    ('MNSIM/Hardware_Model/Device.py', '2995ffd7424d47019f5375fc067c9fd83ea83621'),
    ('MNSIM/Hardware_Model/__init__.py', '7b35b093a4d5ed116e8beda48153bd4b9cfd67f1'),
    ('MNSIM/Interface/__init__.py', 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'),
    ('MNSIM/Interface/interface.py', 'b12bb3eae12852e6d5337e77fdad708e0c59a881'),
    ('MNSIM/Interface/network.py', '2380519d55b69a0e7510246bc85b3b2de9b87665'),
    ('MNSIM/Interface/quantize.py', '3e7da17b9ee3df2f5a0d154958fe3052141d54a1'),
    ('MNSIM/__init__.py', 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'),
)


def source_inventory(root):
    entries = []
    package = root / "MNSIM"
    if package.is_symlink() or not package.is_dir():
        raise ValueError("expected regular MNSIM directory")
    for directory, directories, files in os.walk(package, followlinks=False):
        for name in directories:
            if (Path(directory) / name).is_symlink():
                raise ValueError("symlink in source tree")
        directories[:] = [name for name in directories if name != "__pycache__"]
        for name in files:
            if not name.endswith(".py"):
                continue
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError("nonregular or linked source file")
            data = path.read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            entries.append((path.relative_to(root).as_posix(), blob))
    return sorted(entries)


def fingerprint(entries):
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def prune(root):
    root = Path(root).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a regular pinned clone directory")
    entries = source_inventory(root)
    if fingerprint(entries) != FULL_SOURCE_SHA256:
        raise ValueError("refusing to prune: full historical source fingerprint differs")
    config = root / "SimConfig.ini"
    if (config.is_symlink() or not config.is_file() or config.stat().st_nlink != 1
            or hashlib.sha256(config.read_bytes()).hexdigest() != SIMCONFIG_SHA256):
        raise ValueError("refusing to prune: historical SimConfig differs")
    selected = [entry for entry in entries if entry[0] in dict(ACCURACY_SOURCE_INVENTORY)]
    if tuple(selected) != ACCURACY_SOURCE_INVENTORY or fingerprint(selected) != SUBSET_SOURCE_SHA256:
        raise ValueError("audited accuracy inventory differs")
    allowed = set(dict(ACCURACY_SOURCE_INVENTORY)) | {"SimConfig.ini"}
    # Bottom-up removal never traverses a symlink. Root must be a disposable
    # private build clone, with no concurrent writers, not a shared source cache.
    for directory, directories, files in os.walk(root, topdown=False, followlinks=False):
        for name in files:
            path = Path(directory) / name
            if path.relative_to(root).as_posix() not in allowed:
                path.unlink()
        for name in directories:
            path = Path(directory) / name
            if path.is_symlink():
                path.unlink()
            elif not any(path.iterdir()):
                path.rmdir()
    if fingerprint(source_inventory(root)) != SUBSET_SOURCE_SHA256:
        raise ValueError("post-prune source inventory differs")
    remaining = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if remaining != allowed:
        raise ValueError("unexpected post-prune artifacts")
    return {"backend_commit": HISTORICAL_COMMIT, "source_scope": "accuracy_subset",
            "source_sha256": SUBSET_SOURCE_SHA256, "python_file_count": len(selected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(prune(args.backend_root), sort_keys=True))


if __name__ == "__main__":
    main()
