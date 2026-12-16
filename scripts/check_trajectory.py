#!/usr/bin/env python3
"""Check an ATIF trajectory locally without printing the recorded content."""
import argparse
from pathlib import Path

from harbor.models.trajectories.trajectory import Trajectory
from pydantic import ValidationError


def check_trajectory(path: Path) -> Trajectory:
    if path.is_symlink() or not path.is_file():
        raise ValueError('Select a regular trajectory JSON file.')
    try:
        record = Trajectory.model_validate_json(path.read_bytes())
    except ValidationError as error:
        # Native validation messages can contain raw prompts and tool output.
        problem = error.errors(include_input=False, include_context=False, include_url=False)[0]
        raise ValueError(f'Invalid Harbor ATIF trajectory ({problem["type"]}).') from None
    if 'schema_version' not in record.model_fields_set:
        raise ValueError('Include the recorded ATIF schema_version.')
    if not any(step.source == 'agent' for step in record.steps):
        raise ValueError('The record contains no agent step.')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    try:
        trajectory = check_trajectory(args.path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'{trajectory.schema_version} · {len(trajectory.steps)} top-level steps')
    print('Structure checked. Review content and permissions before sharing.')
