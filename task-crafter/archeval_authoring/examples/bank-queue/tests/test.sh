#!/bin/sh
set -eu
mkdir -p /logs/verifier
python3 -I /tests/grade.py /app/schedule.json /logs/verifier/reward.json
