"""Design validation and identities of the scored MNSIM graph."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from paper_model_contract import paper_operators, validate_paper_design


class DesignError(ValueError):
    pass


def validate_design(value: Any) -> dict[str, Any]:
    try:
        return validate_paper_design(value)
    except ValueError as exc:
        raise DesignError(str(exc)) from exc


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def design_digest(design: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(validate_design(design))).hexdigest()


def graph_descriptor(design: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the exact scored operator/quantization graph."""
    graph = paper_operators(validate_design(design), point_shift=0)
    # The protocol binds ADC/range settings separately. This identity binds
    # topology and learned precisions without inventing a default range.
    for row in graph:
        row.pop("point_shift", None)
    return graph


def graph_digest(design: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(graph_descriptor(design))).hexdigest()
