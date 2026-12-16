"""One trace-run for the evaluator service: the isolated evaluation of one trace by /opt/eval's own
evaluate_trace, the function `evaluate.py` runs for each trace when scoring. Prints its result as one JSON
line. Run by server.py in a session of its own, so that a cancelled job's processes can be ended whole.

usage: run_trace.py EVAL_DIR BUILT REPORT TRACE RUN_DIR WARMUP INSTRUCTIONS
"""
import json
import os
import sys
from pathlib import Path


def main() -> int:
    eval_dir, built, report, trace, run_dir, warmup, instructions = sys.argv[1:8]
    sys.dont_write_bytecode = True
    sys.path.insert(0, eval_dir)
    import build  # noqa: E402
    import evaluate  # noqa: E402

    built = Path(built)
    report = json.loads(Path(report).read_text())
    kit = build.kit_record(Path(eval_dir) / "kit")
    config = evaluate.base_config(Path(eval_dir) / "config.json")
    as_user = evaluate.NOBODY if os.geteuid() == 0 else None
    result = evaluate.evaluate_trace(Path(trace), built, report, Path(run_dir), kit, config, int(warmup), int(instructions),
                                     as_user=as_user)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
