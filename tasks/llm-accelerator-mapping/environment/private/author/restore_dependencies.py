"""Restore exact published wheels at image build time; runtime stays offline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def restore(assets: Path) -> list[dict]:
    manifest = json.loads((assets / "runtime-dependencies.json").read_text())
    destination = assets / "wheels"
    destination.mkdir(parents=True, exist_ok=True)
    receipts = []
    for filename, expected in manifest["wheels"].items():
        if Path(filename).name != filename:
            raise ValueError("Invalid dependency filename")
        target = destination / filename
        if target.exists():
            data = target.read_bytes()
            origin = "existing hash-verified wheel"
        else:
            package, version = filename.split("-", 2)[:2]
            with urllib.request.urlopen(
                f"https://pypi.org/pypi/{package}/{version}/json", timeout=60
            ) as response:
                metadata = json.load(response)
            matches = [entry for entry in metadata["urls"]
                       if entry["filename"] == filename
                       and entry["digests"]["sha256"] == expected]
            if len(matches) != 1:
                raise ValueError("Published wheel does not match the frozen manifest")
            origin = matches[0]["url"]
            if not origin.startswith("https://files.pythonhosted.org/"):
                raise ValueError("Unexpected wheel distribution host")
            with urllib.request.urlopen(origin, timeout=120) as response:
                data = response.read(64 * 1024 * 1024 + 1)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Dependency wheel checksum mismatch: " + filename)
        target.write_bytes(data)
        receipts.append({"filename": filename, "sha256": expected,
                         "size_bytes": len(data), "origin": origin})
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(restore(args.assets), indent=2))
