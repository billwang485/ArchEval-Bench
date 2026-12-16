"""The configuration the timing rule synthesizes the FPU operation groups at: the design's configuration with
every FPU latency at 0, that is every field whose name starts with lat_ and whose value is an integer, at
any depth of the configuration (JSON5, as the repository's clustergen reads it), set to 0.

    lat0.py <cfg/default.json> <cfg/lat0.json>
"""
import json
import sys

import json5


def zero(x):
    if isinstance(x, dict):
        return {k: 0 if k.startswith('lat_') and isinstance(v, int) and not isinstance(v, bool) else zero(v)
                for k, v in x.items()}
    if isinstance(x, list):
        return [zero(v) for v in x]
    return x


if __name__ == '__main__':
    with open(sys.argv[1]) as f:
        cfg = json5.load(f)
    with open(sys.argv[2], 'w') as f:
        json.dump(zero(cfg), f, indent=2)
        f.write('\n')
