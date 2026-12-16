#!/usr/bin/env python3
"""Per module of a Yosys log of the repository's flow: ABC's delay after mapping (before buffering)
and its final delay after buffering and gate resizing (the delay of the netlist that is reported).
    abc_delays.py <yosys log> [--top N]  ->  lines: final_ps mapped_ps module"""
import re
import sys

MOD = re.compile(r"Extracting gate netlist of module `\\?([^']+)'")
DLY = re.compile(r'Delay =\s*([0-9.]+) ps')


def parse(path):
    out, mod, mapped, final_next = [], None, None, False
    for line in open(path, errors='replace'):
        m = MOD.search(line)
        if m:
            mod, mapped, final_next = m.group(1), None, False
            continue
        if mod is None:
            continue
        if 'Final timing:' in line:
            final_next = True
            continue
        d = DLY.search(line)
        if d:
            if final_next:
                out.append((float(d.group(1)), mapped, mod))
                mod = None
            else:
                mapped = float(d.group(1))
    return out


if __name__ == '__main__':
    rows = sorted(parse(sys.argv[1]), reverse=True)
    n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == '--top' else len(rows)
    for f, m, mod in rows[:n]:
        print(f'{f:10.2f} {m if m is not None else float("nan"):10.2f} {mod}')
