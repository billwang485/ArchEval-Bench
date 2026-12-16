#!/usr/bin/env python3
"""Instruction-record I/O only; contains no performance model."""
import argparse
import gzip
import lzma
import json
from pathlib import Path
import struct
from typing import NamedTuple

LAYOUT = struct.Struct("<QBB2B4B2Q4Q")


class Record(NamedTuple):
    ip: int
    branch_flag: int
    taken_flag: int
    destination_registers: tuple
    source_registers: tuple
    destination_memory: tuple
    source_memory: tuple


def decode(payload):
    fields = LAYOUT.unpack(payload)
    return Record(fields[0], fields[1], fields[2], fields[3:5], fields[5:9], fields[9:11], fields[11:15])


def records(path):
    """Yield every complete record of a .gz or .xz file. Bytes after the last complete record (an
    incomplete record) are not yielded; `trailing_bytes(path)` counts them."""
    opener = lzma.open if str(path).endswith(".xz") else gzip.open
    with opener(path, "rb") as stream:
        rest = b""
        while block := stream.read(64 * 16384):
            block = rest + block
            whole = len(block) - len(block) % 64
            for offset in range(0, whole, 64):
                yield decode(block[offset:offset+64])
            rest = block[whole:]


def trailing_bytes(path):
    """Number of bytes after the last complete 64-byte record of a .gz or .xz file."""
    opener = lzma.open if str(path).endswith(".xz") else gzip.open
    size = 0
    with opener(path, "rb") as stream:
        while block := stream.read(1 << 24):
            size += len(block)
    return size % 64


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--preview", type=int, default=3)
    args = ap.parse_args()
    if args.preview < 1:
        ap.error("Preview count must be positive")
    for index, record in enumerate(records(args.trace)):
        print(json.dumps({"record_index": index, **record._asdict()}))
        if index + 1 == args.preview:
            break
    print(json.dumps({"scope": "preview only; not a complete integrity or timing check"}))


if __name__ == "__main__":
    main()
