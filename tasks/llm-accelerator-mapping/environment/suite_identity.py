"""Validate the immutable eight-case catalog before admitting any mapping."""
import hashlib
import json
from pathlib import Path
import re

from instance_identity import verify_instance


def verify_suite(root: Path):
    manifest = json.loads((root / "suite.json").read_text())
    ids = manifest.get("case_ids")
    if (manifest.get("schema_version") != 1 or not isinstance(ids, list) or len(ids) != 8
            or any(not isinstance(case, str) or not re.fullmatch(r"[a-z][a-z0-9-]{1,80}", case)
                   for case in ids) or len(set(ids)) != 8
            or set(manifest.get("case_identity_sha256", {})) != set(ids)
            or manifest.get("evaluator_limits") != {"max_calls": 160, "timeout_seconds": 120}):
        raise ValueError("Invalid eight-case catalog")
    cases = {}
    for case in ids:
        directory = root / "cases" / case
        identity_bytes = (directory / "instance.json").read_bytes()
        if hashlib.sha256(identity_bytes).hexdigest() != manifest["case_identity_sha256"][case]:
            raise ValueError("Case identity checksum mismatch")
        identity = verify_instance(directory)
        if identity["id"] != case:
            raise ValueError("Case identifier mismatch")
        cases[case] = identity
    return cases
