#!/usr/bin/env python3
"""Make the pinned Accelergy CACTI plug-in safe on a read-only rootfs."""

from __future__ import annotations

import hashlib
from pathlib import Path


PLUGIN = Path(
    "/usr/local/share/accelergy/estimation_plug_ins/"
    "accelergy-cacti-plug-in/cacti_wrapper.py"
)
EXPECTED_SHA256 = "74369699dc0a9286d936bfaaf7b53d66ef455fdf05999addce46fafbd0b4aac5"
REPLACEMENTS = (
    (
        "CACTI_RECORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cacti_records.pkl')\n",
        "CACTI_RECORDS_FILE = os.path.join(tempfile.gettempdir(), 'dosa-cacti-records.pkl')\n",
        1,
    ),
    (
        "        csv_file_path = cacti_exec_dir + '/' + cfg_file_name + '.out'\n",
        "        csv_file_path = os.path.join(tempfile.gettempdir(), cfg_file_name + '.out')\n",
        2,
    ),
    (
        "        populated_cfg_file_path = cacti_exec_dir + '/' + cfg_file_name\n",
        "        populated_cfg_file_path = os.path.join(tempfile.gettempdir(), cfg_file_name)\n",
        2,
    ),
    (
        "        shutil.copyfile(default_cfg_file_path, cacti_exec_dir + '/' + cfg_file_name)\n",
        "        shutil.copyfile(default_cfg_file_path, populated_cfg_file_path)\n",
        1,
    ),
    (
        "        exec_list = [cacti_exec_path, '-infile', cfg_file_name]\n",
        "        exec_list = [cacti_exec_path, '-infile', populated_cfg_file_path]\n",
        2,
    ),
)


def patched_source(source: str, expected_sha256: str = EXPECTED_SHA256) -> str:
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(f"unexpected pinned CACTI wrapper sha256: {digest}")
    for old, new, expected_count in REPLACEMENTS:
        if source.count(old) != expected_count:
            raise RuntimeError("pinned CACTI wrapper structure changed")
        source = source.replace(old, new)
    return source


def main() -> None:
    source = PLUGIN.read_text()
    PLUGIN.write_text(patched_source(source))


if __name__ == "__main__":
    main()
