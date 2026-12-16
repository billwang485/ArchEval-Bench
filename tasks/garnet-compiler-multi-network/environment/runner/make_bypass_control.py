#!/usr/bin/env python3
"""Build the 'bypass_pe' control from a known-valid design (Python 3.6+, standard library).

    make_bypass_control.py VALID_DIR OUT_DIR [--ports data2] [--all-inputs] [--expect-count N]

VALID_DIR holds the five design files. OUT_DIR gets the same five files; only design_top.json
differs: for every top-level global.PE whose selected operand port is driven by another instance
(not a constant) and whose register mode for that port is DELAY (3), the mode is set to BYPASS (2)
in the 84-bit instruction constant on the PE's `inst` port. Default port data2 (field inst[58:57]);
--all-inputs changes every connected data/bit operand. Placement, routing and packing are unchanged.
The edit is textual (only the affected "84'h..." strings change) and is verified by re-parsing.
Prints a JSON summary on stdout.
"""
import argparse
import collections
import json
import os
import re
import shutil
import sys

ARTIFACTS = ('design_top.json', 'design.packed', 'design.place', 'design.route', 'design_meta.json')
MODE_FIELDS = {'data0': (21, 23), 'data1': (39, 41), 'data2': (57, 59),
               'bit0': (75, 77), 'bit1': (78, 80), 'bit2': (81, 83)}
DELAY, BYPASS = 3, 2


def set_field(inst, lo, hi, value):
    mask = ((1 << (hi - lo)) - 1) << lo
    return (inst & ~mask) | ((value << lo) & mask)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('valid_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--ports', default='data2', help='comma-separated PE operands to set to BYPASS')
    ap.add_argument('--all-inputs', action='store_true', help='all of data0..2 and bit0..2')
    ap.add_argument('--expect-count', type=int, default=None, help='fail unless exactly N operands change')
    a = ap.parse_args(argv)
    ports = list(MODE_FIELDS) if a.all_inputs else [p.strip() for p in a.ports.split(',') if p.strip()]
    for p in ports:
        if p not in MODE_FIELDS:
            ap.error('unknown port %s' % p)

    src = os.path.join(a.valid_dir, 'design_top.json')
    with open(src) as f:
        text = f.read()
    d = json.loads(text)
    top_ns, top_mod = d['top'].split('.', 1)
    mod = d['namespaces'][top_ns]['modules'][top_mod]
    insts = mod['instances']
    peers = collections.defaultdict(list)
    for x, y in mod.get('connections', []):
        peers[x].append(y)
        peers[y].append(x)

    def is_const(name):
        v = insts.get(name, {})
        return v.get('genref') == 'coreir.const' or v.get('modref') in ('corebit.const', 'coreir.const')

    def connected(pe, port):
        ends = list(peers.get('%s.%s' % (pe, port), []))
        for k, lst in peers.items():
            if k.startswith('%s.%s.' % (pe, port)):
                ends += lst
        return any(not is_const(e.split('.')[0]) for e in ends)

    const_users = collections.Counter()
    for k in insts:
        for e in peers.get(k + '.out', []):
            if e.endswith('.inst'):
                const_users[k] += 1

    edits = {}          # const instance -> (old hex, new hex)
    changed = collections.Counter()
    op7 = collections.Counter()
    for pe, v in sorted(insts.items()):
        if v.get('modref') != 'global.PE':
            continue
        consts = [e.split('.')[0] for e in peers.get(pe + '.inst', [])
                  if insts.get(e.split('.')[0], {}).get('genref') == 'coreir.const']
        if len(consts) != 1:
            raise SystemExit('PE %s: expected one inst constant, found %r' % (pe, consts))
        c = consts[0]
        old_s = str(insts[c]['modargs']['value'][1])
        width, hexpart = old_s.split("'h")
        inst = int(hexpart, 16)
        new = inst
        for p in ports:
            lo, hi = MODE_FIELDS[p]
            if ((inst >> lo) & 3) == DELAY and connected(pe, p):
                new = set_field(new, lo, hi, BYPASS)
                changed[p] += 1
        if new != inst:
            if const_users[c] != 1:
                raise SystemExit('instruction constant %s is shared by %d PEs; refusing a partial edit'
                                 % (c, const_users[c]))
            edits[c] = (old_s, "%s'h%0*x" % (width, len(hexpart), new))
            op7[inst & 0x7F] += 1

    total = sum(changed.values())
    if a.expect_count is not None and total != a.expect_count:
        raise SystemExit('changed %d operands, expected %d' % (total, a.expect_count))

    # textual edit inside the top module: '"<const>":{ ... "modargs":{"value":[[...],"<old>"]}'
    m_top = re.search(r'"%s"\s*:\s*\{' % re.escape(top_mod), text)
    if m_top is None:
        raise SystemExit('cannot locate module %s in the text' % top_mod)
    start = m_top.end()
    value_re = re.compile(r'"modargs"\s*:\s*\{\s*"value"\s*:\s*\[\s*\[\s*"BitVector"\s*,\s*\d+\s*\]\s*,\s*"([^"]+)"')
    out = text
    for c, (old_s, new_s) in edits.items():
        key = re.search(r'"%s"\s*:\s*\{' % re.escape(c), out[start:])
        if key is None:
            raise SystemExit('cannot locate constant %s in the top module text' % c)
        pos = start + key.end()
        mv = value_re.search(out, pos, pos + 1000)
        if mv is None or mv.group(1) != old_s:
            raise SystemExit('value of %s not found where expected' % c)
        out = out[:mv.start(1)] + new_s + out[mv.end(1):]

    # verify: identical JSON except the edited constant values
    d2 = json.loads(out)
    mod2 = d2['namespaces'][top_ns]['modules'][top_mod]
    for c, (old_s, new_s) in edits.items():
        if mod2['instances'][c]['modargs']['value'][1] != new_s:
            raise SystemExit('verification failed for %s' % c)
        mod2['instances'][c]['modargs']['value'][1] = old_s
    if d2 != d:
        raise SystemExit('verification failed: unexpected structural difference')

    os.makedirs(a.out_dir, exist_ok=True)
    for name in ARTIFACTS:
        if name == 'design_top.json':
            continue
        shutil.copyfile(os.path.join(a.valid_dir, name), os.path.join(a.out_dir, name))
    with open(os.path.join(a.out_dir, 'design_top.json'), 'w') as f:
        f.write(out)
    print(json.dumps({'out_dir': os.path.abspath(a.out_dir), 'ports': ports,
                      'operands_set_to_bypass': dict(changed), 'total': total,
                      'pes_changed': len(edits), 'op7_of_changed_pes': {str(k): v for k, v in sorted(op7.items())}}))
    return 0


def build(valid_dir, out_dir):
    """make_controls.build hook: data2 of every PE with a DELAY-mode, instance-driven data2 set to BYPASS."""
    code = main([valid_dir, out_dir, '--ports', 'data2'])
    if code:
        raise RuntimeError('bypass control could not be built')


if __name__ == '__main__':
    sys.exit(main())
