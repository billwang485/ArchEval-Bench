#!/usr/bin/env python3
"""Pipeline depth of the FPU operation groups, the flip-flops a group keeps with every latency at 0, and whether
a group with every FPU latency at 0 is the group of the design's configuration.

Counted ports (one list for the depth and the on-path rule): every input bit but those of LEFT_OUT_INPUTS
(clock, reset, flush, the handshake, the hart number, and the rounding-mode, format and vector selects), and every
output bit but those of LEFT_OUT_OUTPUTS (the handshake to the operands) and constant bits. A port left out keeps
upstream's direction and at most its width where the group has it (the format selects at most 4 bits;
ppa_summary.py), and hart_id_i comes, bit for bit, from the
core complex's hart_id_i as upstream's.

Depth: a group (fpnew_opgroup_block) as the synthesis flow's front end elaborates it (yosys-slang and proc, the
flow's file list), flattened (ppa_result.flatten): the fewest edge-triggered flip-flops on any path from a counted
input bit to a counted output bit, a flip-flop counting where the path enters it through a clocked input (data,
enable, synchronous reset); latches and asynchronous inputs count nothing; a memory's write port counts one towards
its read ports (memories). That is the number of cycles the group's result takes at least, which the timing rule
divides the group's latency-0 delay by (plus one).

Latency-0 flip-flops (on_path): with every latency at 0, the flip-flops, latches and memories of the group, flattened,
that lie on a path from a counted input to a counted output (an input of the cell reached from a counted input bit,
its output reaching a counted output bit, through any cells, a memory's write ports reaching its read ports); the
timing rule allows none. A table (a memory nothing writes, read without a clock, as Yosys makes of a case of
constants) is combinational, not state.

    latency.py <design tree (RTL generated, target/asic/yosys/tmp/snitch.flist written)> <out dir>
        Every operation group of every core complex; writes <out>/latency.json:
        {"groups": {"<group module>": {"core": i, "group": <its name, core index normalized>, "stages": N, ...}}}

The same group with every latency at 0 (tie): the group at the design's configuration and the group
synthesized with every latency at 0, each flattened whole (keep_hierarchy attributes cleared), its
pipeline's flush (flush_i) held at 0 and constants folded (opt_expr); in the configured group every flip-flop the latency-0 group does not have (by
the name of the net it drives) is removed, the bits it drove taking the value it loads (its data input
without the branches that hold its own output); constants are then folded again in both. The two must
then compute every output but the handshake to the operands (in_ready_o, busy_o) with the same cells
connected the same way, from the inputs and from the flip-flops both have, these with the same kind and
parameters (where the configured group has the output of a pipeline register that never loads, its enable
constant 0, the latency-0 group may have anything; ppa_summary.py allows such bits only where upstream's same
group has them, as many): the latency-0 group is the configured group without its pipeline registers.

    latency.py --tie <configured group (groups/*.json.gz of a core part)> <latency-0 group (group.json.gz of a group part)> <work dir>
        prints {"same": bool, "outputs_differing": [...], ...}
    latency.py --tie-all <plan.json> <area dir> <timing dir> <work dir>
        every group of the plan (ppa_summary.py); writes <work dir>/tie.json
"""
import collections
import gzip
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TOP = 'snitch_cluster_wrapper'
GROUP = re.compile(r'^\\?(fpnew_opgroup_block\$' + re.escape(TOP) + r'\.i_cluster\.gen_core\[(\d+)\]\.\S+)$')
FF_TYPES = re.compile(r'^\$(_?)(s?dff|adff|dffe|adffe|sdffe|sdffce|dffsr|dffsre|aldff|aldffe|dlatch|adlatch|dlatchsr|_DFF|_SDFF|_DLATCH)')
# State: flip-flops, latches and memories (coarse and gate-level cells), for the on-path rule.
STATE = re.compile(r'^\$(_?)(s?dff|adff|dffe|adffe|sdffe|sdffce|dffsr|dffsre|aldff|aldffe|dlatch|adlatch|dlatchsr|_DFF|_SDFF|'
                   r'_DLATCH|_ALDFF|_SR_|_FF_|mem|sr$|ff$|anyinit$)')
# Edge-triggered flip-flops (coarse and gate-level cells), the only cells a pipeline stage is counted at.
CLOCKED = re.compile(r'^\$(dff|dffe|adff|adffe|sdff|sdffe|sdffce|aldff|aldffe|dffsr|dffsre|_DFF_|_DFFE_|_SDFF_|_SDFFE_|'
                     r'_SDFFCE_|_DFFSR_|_DFFSRE_|_ALDFF_|_ALDFFE_)')
# Their asynchronous inputs (reset, set, clear, load): a path through them takes no clock edge.
ASYNC_PORTS = {'ARST', 'ALOAD', 'AD', 'SET', 'CLR', 'S', 'L'}
HANDSHAKE = {'in_ready_o', 'busy_o'}
# Ports the depth and the on-path rule do not count (a group may lack any of them; one it has keeps
# upstream's direction and width, ppa_summary.py).
LEFT_OUT_INPUTS = ('clk_i', 'rst_ni', 'flush_i', 'in_valid_i', 'out_ready_i', 'hart_id_i', 'rnd_mode_i', 'src_fmt_i',
                   'dst_fmt_i', 'vectorial_op_i')
LEFT_OUT_OUTPUTS = ('in_ready_o', 'busy_o')
# The pipeline's flush: it clears the pipeline registers, which the latency-0 group does not have.
FLUSH = {'flush_i'}


def stage_weight(cell_type, port):
    """1 for a clocked input (data, enable, synchronous reset, clock) of an edge-triggered flip-flop, else 0:
    latches, asynchronous inputs and every other cell pass a value on within the cycle."""
    if not CLOCKED.match(cell_type) or port in ASYNC_PORTS:
        return 0
    if port == 'R' and not cell_type.startswith('$_SDFF'):
        return 0
    return 1


def memories(cells):
    """How the memories of a flattened netlist behave on a path: (roms, arcs). roms: the read ports (cell paths) of
    memories no port writes, without a clock: tables, combinational from address to data, whatever Yosys made of a
    constant case. arcs: (input bit of a write port, data bit of a read port of the same memory): a value written
    is read a cycle later or more."""
    writes, reads = collections.defaultdict(list), collections.defaultdict(list)
    for t, pa, dirs, conns, path in cells:
        if t.startswith('$memwr'):
            writes[pa.get('MEMID')].append([b for p, bits in conns.items() if dirs.get(p) == 'input' and p != 'CLK'
                                            for b in bits if isinstance(b, int)])
        elif t.startswith('$memrd'):
            reads[pa.get('MEMID')].append((path, pa, [b for b in conns.get('DATA', []) if isinstance(b, int)]))
    roms, arcs = set(), []
    for mem, rs in reads.items():
        for path, pa, data in rs:
            if mem not in writes and not int(str(pa.get('CLK_ENABLE', '0')), 2):
                roms.add(path)
            for w in writes.get(mem, ()):
                arcs += [(i, o) for i in w for o in data]
    return roms, arcs


def counted(ports):
    """(counted input bits, counted output bits) of a flattened netlist's ports (constants left out)."""
    src = [b for p, v in sorted(ports.items()) if v['direction'] == 'input' and p.lstrip('\\') not in LEFT_OUT_INPUTS
           for b in v['bits'] if isinstance(b, int)]
    dst = {b for p, v in ports.items() if v['direction'] == 'output' and p.lstrip('\\') not in LEFT_OUT_OUTPUTS
           for b in v['bits'] if isinstance(b, int)}
    return src, dst


def depth(ports, cells):
    """Fewest edge-triggered flip-flops on a path from a counted input to a counted output of a flattened netlist
    (ppa_result.flatten), each entered through a clocked input (stage_weight): (stages or None, counted output
    bits reached, counted output bits)."""
    src, dst = counted(ports)
    # Edges from each input bit of a cell to each output bit, weight 1 through a flip-flop's clocked input.
    edges = collections.defaultdict(list)
    for t, _, dirs, conns, _ in cells:
        outs = [b for p, bits in conns.items() if dirs.get(p) == 'output' for b in bits if isinstance(b, int)]
        for p, bits in conns.items():
            if dirs.get(p) != 'input':
                continue
            w = stage_weight(t, p)
            for i in bits:
                if isinstance(i, int):
                    for o in outs:
                        edges[i].append((o, w))
    for i, o in memories(cells)[1]:
        edges[i].append((o, 1))
    # 0-1 breadth-first search from all counted input bits.
    dist = {b: 0 for b in src}
    dq = collections.deque(src)
    while dq:
        u = dq.popleft()
        for v, w in edges.get(u, ()):
            if dist.get(v, 1 << 30) > dist[u] + w:
                dist[v] = dist[u] + w
                (dq.appendleft if w == 0 else dq.append)(v)
    reached = [dist[b] for b in dst if b in dist]
    return (min(reached) if reached else None), len(reached), len(dst)


def on_path(ports, cells, examples=8):
    """The flip-flops, latches and memories (STATE) of a flattened netlist that lie on a path from a counted input
    to a counted output, through any cells: {"bits": their output bits, "cells": [{"cell", "type", "bits", "from" (counted
    inputs reaching it), "to" (counted outputs it reaches)}, ...] (the widest, at most examples)}."""
    src, dst = counted(ports)
    fwd, bwd = collections.defaultdict(list), collections.defaultdict(list)
    for t, _, dirs, conns, _ in cells:
        outs = [b for p, bits in conns.items() if dirs.get(p) == 'output' for b in bits if isinstance(b, int)]
        for p, bits in conns.items():
            if dirs.get(p) == 'input':
                for i in bits:
                    if isinstance(i, int):
                        for o in outs:
                            fwd[i].append(o)
                            bwd[o].append(i)
    roms, arcs = memories(cells)
    for i, o in arcs:
        fwd[i].append(o)
        bwd[o].append(i)

    def reach(start, adj):
        seen, stack = set(start), list(start)
        while stack:
            for v in adj.get(stack.pop(), ()):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen
    after, before = reach(src, fwd), reach(dst, bwd)
    srcset = set(src)
    port_of = {}
    for p, v in ports.items():
        for b in v['bits']:
            if isinstance(b, int):
                port_of.setdefault(b, p.lstrip('\\'))
    found, bits = [], 0
    for t, _, dirs, conns, path in cells:
        if not STATE.match(t) or path in roms:
            continue
        # A read port: the value it gives comes from its address or from what the write ports wrote.
        ins = [b for p, bs in conns.items() if (dirs.get(p) == 'input' or t.startswith('$memrd')) for b in bs
               if isinstance(b, int) and b in after]
        outs = [b for p, bs in conns.items() if dirs.get(p) == 'output' for b in bs if isinstance(b, int) and b in before]
        if ins and outs:
            q = [b for p, bs in conns.items() if dirs.get(p) == 'output' for b in bs]
            bits += len(q)
            found.append((len(q), path, t, set(ins), set(outs)))
    out = []
    for n, path, t, ins, outs in sorted(found, key=lambda x: (-x[0], x[1]))[:examples]:
        # The counted ports at either end, for the message.
        f = sorted({port_of[b] for b in reach(ins, bwd) if b in srcset})
        o = sorted({port_of[b] for b in reach(outs, fwd) if b in port_of and b in dst})
        out.append({'cell': path.lstrip('\\'), 'type': t, 'bits': n, 'from': f, 'to': o})
    return {'bits': bits, 'cells': out}


def yosys(script, log, quiet=True):
    p = subprocess.run(['yosys'] + (['-q'] if quiet else []) + ['-p', script], capture_output=True, text=True)
    open(log, 'a').write(p.stdout + p.stderr)
    if p.returncode:
        sys.exit('yosys failed, see ' + log)
    return p.stdout


def load(path):
    with (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------
# The tie between a configured group and its latency-0 synthesis.

def through_yosys(modules, top, script, path, log):
    """modules (a JSON netlist's modules) through Yosys: read, hierarchy -top top, the script; the top module
    as Yosys writes it, and the black boxes it uses."""
    json.dump({'creator': 'latency.py', 'modules': modules}, open(path, 'w'))
    yosys(f'read_json {path}; hierarchy -top {top}; {script}; write_json {path}', log)
    mods = load(path)['modules']
    os.remove(path)
    return mods[top], {k: v for k, v in mods.items() if v.get('attributes', {}).get('blackbox')}


def ff_names(m):
    """{flip-flop cell name: [the net names (name, bit index) of each of its output bits]}."""
    alias = collections.defaultdict(list)
    for n, v in m.get('netnames', {}).items():
        if n.startswith('$'):
            continue
        for i, b in enumerate(v['bits']):
            if isinstance(b, int):
                alias[b].append((n, i))
    out = {}
    for cn, c in m.get('cells', {}).items():
        if FF_TYPES.match(c['type']):
            q = c['connections'].get('Q', [])
            out[cn] = [sorted(alias.get(b, [])) for b in q]
    return out


def cone_hashes(m, state_ffs, cuts=None, ctx=None):
    """For every output port bit (but the handshake's), and for every input of every flip-flop in
    state_ffs ({cell name: anchor}): a hash of the cells and connections that compute it, back to the
    inputs, constants, those flip-flops' outputs and the bits in cuts ({bit: label}). A combinational loop
    gives None. With ctx (a dict), the bit hash function, drivers and cells are left in it."""
    import hashlib
    drv, inputs = {}, {}
    for p, v in m['ports'].items():
        if v['direction'] in ('input', 'inout'):
            for i, b in enumerate(v['bits']):
                if isinstance(b, int):
                    inputs[b] = '%s[%d]' % (p, i)
    cells = m['cells']
    for cn, c in cells.items():
        dirs = c.get('port_directions', {})
        for p, bits in c['connections'].items():
            if dirs.get(p) == 'output':
                for k, b in enumerate(bits):
                    if isinstance(b, int):
                        drv[b] = (cn, p, k)
    memo_cell, memo_bit = {}, {}

    def H(s):
        return hashlib.blake2b(s.encode(), digest_size=10).hexdigest()

    cuts = cuts or {}

    def bit_hash(b):
        if not isinstance(b, int):
            return 'c' + b
        if b in memo_bit:
            return memo_bit[b]
        if b in cuts:
            return 'k' + cuts[b]
        if b in inputs:
            return 'i' + inputs[b]
        if b not in drv:
            return 'u'
        cn, p, k = drv[b]
        if cn in state_ffs:
            # A flip-flop both groups have: its kind and parameters (its reset value) are part of what it gives.
            c = cells[cn]
            return 's%s.%s[%d]|%s|%s' % (state_ffs[cn], p, k, c['type'],
                                         json.dumps(sorted((q, str(v)) for q, v in c.get('parameters', {}).items())))
        return None  # computed by the walk below

    def walk(b0):
        """Iterative post-order over the cells driving b0."""
        stack, on_stack = [b0], set()
        while stack:
            b = stack[-1]
            if bit_hash(b) is not None or b in memo_bit:
                stack.pop()
                continue
            cn, p, k = drv[b]
            if cn in memo_cell:
                memo_bit[b] = H('%s/%s/%d' % (memo_cell[cn], p, k)) if memo_cell[cn] else None
                stack.pop()
                continue
            c = cells[cn]
            dirs = c.get('port_directions', {})
            pending = [x for q, bits in c['connections'].items() if dirs.get(q) != 'output'
                       for x in bits if bit_hash(x) is None and x not in memo_bit]
            if pending:
                if cn in on_stack:
                    memo_cell[cn] = ''  # combinational loop
                    memo_bit[b] = None
                    stack.pop()
                    continue
                on_stack.add(cn)
                stack.extend(pending)
                continue
            parts = [c['type'], json.dumps(sorted((q, str(v)) for q, v in c.get('parameters', {}).items()))]
            bad = False
            for q in sorted(c['connections']):
                if dirs.get(q) == 'output':
                    continue
                hs = [bit_hash(x) if bit_hash(x) is not None else memo_bit.get(x) for x in c['connections'][q]]
                if any(h is None for h in hs):
                    bad = True
                parts.append(q + '=' + ','.join(h or '?' for h in hs))
            memo_cell[cn] = '' if bad else H('|'.join(parts))
            on_stack.discard(cn)
            memo_bit[b] = H('%s/%s/%d' % (memo_cell[cn], p, k)) if memo_cell[cn] else None
            stack.pop()
        h = bit_hash(b0)
        return h if h is not None else memo_bit.get(b0)
    out, bits_of = {}, {}
    for p, v in sorted(m['ports'].items()):
        if v['direction'] == 'output' and p not in HANDSHAKE:
            out['out:' + p] = [walk(b) for b in v['bits']]
            bits_of['out:' + p] = v['bits']
    for cn, anchor in sorted(state_ffs.items(), key=lambda x: x[1]):
        for q, bits in sorted(cells[cn]['connections'].items()):
            if cells[cn].get('port_directions', {}).get(q) != 'output':
                out['ff:%s.%s' % (anchor, q)] = [walk(b) for b in bits]
                bits_of['ff:%s.%s' % (anchor, q)] = bits
    if ctx is not None:
        ctx.update(hash=walk, drv=drv, cells=cells, state=state_ffs, bits=bits_of, cuts=cuts)
    return out


def matches(c0, c1, b0, b1, memo):
    """Whether bit b0 of the latency-0 group and bit b1 of the configured one are computed by the same cells
    connected the same way, a cut bit of the configured group (a never-loading register's) matching
    whatever the latency-0 group has there."""
    if isinstance(b1, int) and b1 in c1['cuts']:
        return True
    h0, h1 = c0['hash'](b0) if isinstance(b0, int) else 'c' + b0, c1['hash'](b1) if isinstance(b1, int) else 'c' + b1
    if h0 is not None and h0 == h1:
        return True
    if not (isinstance(b0, int) and isinstance(b1, int)) or (b0, b1) in memo:
        return memo.get((b0, b1), False)
    memo[(b0, b1)] = False
    d0, d1 = c0['drv'].get(b0), c1['drv'].get(b1)
    if d0 is None or d1 is None or d0[0] in c0['state'] or d1[0] in c1['state'] or d0[1:] != d1[1:]:
        return False
    x0, x1 = c0['cells'][d0[0]], c1['cells'][d1[0]]
    if x0['type'] != x1['type'] or x0.get('parameters', {}) != x1.get('parameters', {}) or set(x0['connections']) != set(x1['connections']):
        return False
    dirs = x0.get('port_directions', {})
    for q in x0['connections']:
        if dirs.get(q) == 'output':
            continue
        a, b = x0['connections'][q], x1['connections'][q]
        if len(a) != len(b) or not all(matches(c0, c1, u, v, memo) for u, v in zip(a, b)):
            return False
    memo[(b0, b1)] = True
    return True


def no_flush(m):
    """The module with its flush input held at 0."""
    bits = {b for p, v in m['ports'].items() if p in FLUSH for b in v['bits'] if isinstance(b, int)}
    for c in m['cells'].values():
        c['connections'] = {p: ['0' if b in bits else b for b in v] for p, v in c['connections'].items()}
    return m


def bypass(m, keep):
    """The module with every flip-flop not in keep removed: the bits it drove take the value it loads, its data
    input with the branches that hold its own output (an enable's) left out."""
    drv = {}
    for cn, c in m['cells'].items():
        if c['type'] in ('$mux', '$_MUX_'):
            for k, y in enumerate(c['connections'].get('Y', [])):
                if isinstance(y, int):
                    drv[y] = (c, k)
    alias = {}
    cells = {}
    for cn, c in m['cells'].items():
        if FF_TYPES.match(c['type']) and cn not in keep and 'D' in c['connections'] and 'Q' in c['connections']:
            for q, d in zip(c['connections']['Q'], c['connections']['D']):
                if not isinstance(q, int):
                    continue
                seen = 0
                while isinstance(d, int) and d in drv and seen < 64:
                    mux, k = drv[d]
                    a, b = mux['connections']['A'][k], mux['connections']['B'][k]
                    if a == q:
                        d = b
                    elif b == q:
                        d = a
                    else:
                        break
                    seen += 1
                alias[q] = d
        else:
            cells[cn] = c

    def res(b):
        n = 0
        while isinstance(b, int) and b in alias and n <= len(alias):
            b = alias[b]
            n += 1
        return b
    cells = {cn: dict(c, connections={p: [res(b) for b in bits] for p, bits in c['connections'].items()})
             for cn, c in cells.items()}
    ports = {p: dict(v, bits=[res(b) for b in v['bits']]) for p, v in m['ports'].items()}
    names = {n: dict(v, bits=[res(b) for b in v['bits']]) for n, v in m.get('netnames', {}).items()}
    return dict(m, cells=cells, ports=ports, netnames=names)


def tie(cfg_path, lat0_path, work):
    os.makedirs(work, exist_ok=True)
    log = os.path.join(work, 'tie.log')
    # Each group whole: hierarchy kept by keep_hierarchy attributes is flattened too.
    prep = 'setattr -unset keep_hierarchy *; setattr -mod -unset keep_hierarchy *; flatten; opt_clean'
    fold = 'opt_expr -keepdc; opt_clean'
    g0, g1 = load(lat0_path), load(cfg_path)
    m0, bb0 = through_yosys(g0['modules'], g0['top'], prep, os.path.join(work, 'lat0.json'), log)
    m1, bb1 = through_yosys(g1['modules'], g1['top'], prep, os.path.join(work, 'cfg.json'), log)
    # The flush held at 0, and folded away.
    m0, _ = through_yosys(dict(bb0, **{g0['top']: no_flush(m0)}), g0['top'], fold, os.path.join(work, 'lat0.json'), log)
    m1, _ = through_yosys(dict(bb1, **{g1['top']: no_flush(m1)}), g1['top'], fold, os.path.join(work, 'cfg.json'), log)
    names0, names1 = ff_names(m0), ff_names(m1)
    q0 = {x for v in names0.values() for bit in v for x in bit}
    # A flip-flop of the configured group is the latency-0 group's when a net name of its output is.
    keep = {cn for cn, v in names1.items() if any(x in q0 for bit in v for x in bit)}
    # A pipeline register that never loads (its enable constant 0 at the configuration: its data input is its
    # own output) holds its reset value, where the latency-0 group passes the operand. What it drives (through
    # later stages too) matches whatever the latency-0 group has in its place: at the configuration it is a
    # constant, so the latency-0 group is not the faster for it.
    removed = {q for cn, c in m1['cells'].items() if cn in names1 and cn not in keep
               for q in c['connections'].get('Q', []) if isinstance(q, int)}
    m1b = bypass(m1, keep)
    driven = {b for c in m1b['cells'].values() for p, bits in c['connections'].items()
              if c.get('port_directions', {}).get(p) == 'output' for b in bits if isinstance(b, int)}
    driven |= {b for v in m1b['ports'].values() if v['direction'] != 'output' for b in v['bits'] if isinstance(b, int)}
    stuck = collections.defaultdict(list)
    for n, v in m1b.get('netnames', {}).items():
        for i, b in enumerate(v['bits']):
            if isinstance(b, int) and b in removed and b not in driven and not n.startswith('$'):
                stuck[b].append((n, i))
    labels = {'%s[%d]' % min(nm) for nm in stuck.values()}
    # The pipeline registers removed; then constants folded, the same for both.
    m1f, _ = through_yosys(dict(bb1, **{g1['top']: m1b}), g1['top'], fold, os.path.join(work, 'cfg.json'), log)
    m0f, _ = through_yosys(dict(bb0, **{g0['top']: m0}), g0['top'], fold, os.path.join(work, 'lat0.json'), log)

    def anchors(m):
        out = {}
        for cn, v in ff_names(m).items():
            first = sorted(x for bit in v for x in bit)
            out[cn] = '%s[%d]' % first[0] if first else cn
        return out

    # The never-loading registers' outputs, found again by name after the folding (configured group only).
    wild = {}
    for n, v in m1f.get('netnames', {}).items():
        for i, b in enumerate(v['bits']):
            if isinstance(b, int) and ('%s[%d]' % (n, i)) in labels:
                wild[b] = '%s[%d]' % (n, i)
    if os.environ.get('TIE_KEEP'):
        json.dump({'lat0': m0f, 'cfg': m1f, 'labels': sorted(labels)}, open(os.path.join(work, 'compared.json'), 'w'))
    c0, c1 = {}, {}
    h0 = cone_hashes(m0f, anchors(m0f), None, c0)
    h1 = cone_hashes(m1f, anchors(m1f), wild, c1)
    loops = sorted(k for h in (h0, h1) for k, v in h.items() if any(x is None for x in v))
    memo = {}
    differing = sorted(k for k in set(h0) | set(h1) if h0.get(k) != h1.get(k) and not (
        k in h0 and k in h1 and len(c0['bits'][k]) == len(c1['bits'][k])
        and all(matches(c0, c1, u, v, memo) for u, v in zip(c0['bits'][k], c1['bits'][k]))))
    return dict(same=not differing and not loops, outputs_differing=differing[:20], loops=loops[:20],
                pipeline_ffs_removed=len(names1) - len(keep), ffs_kept=len(keep), lat0_ffs=len(names0),
                never_loading_bits_cut=len(labels))


def tie_deep(*args):
    """tie() with room for deep cones (the structural match recurses along them)."""
    import threading
    sys.setrecursionlimit(1000000)
    threading.stack_size(1 << 29)
    box = {}

    def go():
        try:
            box['r'] = tie(*args)
        except BaseException as e:  # noqa: BLE001 - reported to the caller
            box['e'] = e
    t = threading.Thread(target=go)
    t.start()
    t.join()
    if 'e' in box:
        raise box['e']
    return box['r']


def tie_all(plan_path, area, timing, work):
    """latency.py --tie for every group of every measured core complex of a plan (ppa_summary.py --make-plan)."""
    from ppa_summary import part_dir
    pl = json.load(open(plan_path))
    out = {}
    for r in pl['reps']:
        for g, v in sorted(pl['groups'][str(r)].items()):
            k = '%d:%s' % (r, g)
            cfg = os.path.join(area, 'core%d' % r, v['file'])
            l0 = os.path.join(timing, part_dir(v['part']), 'group.json.gz')
            try:
                out[k] = tie_deep(cfg, l0, os.path.join(work, 'core%d-%s' % (r, re.sub(r'[^\w.-]', '_', g)[-60:])))
            except (OSError, ValueError, KeyError, SystemExit) as e:
                out[k] = dict(same=False, error='%s: %s' % (type(e).__name__, str(e)[:200]))
            print(k, json.dumps(out[k])[:300], flush=True)
    os.makedirs(work, exist_ok=True)
    json.dump(out, open(os.path.join(work, 'tie.json'), 'w'), indent=1)


def main():
    if sys.argv[1] == '--tie':
        print(json.dumps(tie_deep(sys.argv[2], sys.argv[3], sys.argv[4])))
        return
    if sys.argv[1] == '--tie-all':
        tie_all(*sys.argv[2:6])
        return
    from ppa_result import flatten, norm, subtree
    tree, out = os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, 'latency.log')
    flist = os.path.join(tree, 'target/asic/yosys/tmp/snitch.flist')
    read = (f'plugin -i slang; read_slang --top {TOP} -F {flist} --compat-mode --keep-hierarchy '
            f'--allow-use-before-declare --ignore-unknown-modules')
    # The design read and its processes converted once; each group taken from it with its submodules.
    j = os.path.join(out, 'design.json')
    yosys(f'{read}; hierarchy -top {TOP}; proc; write_json {j}', log)
    mods = load(j)['modules']
    os.remove(j)
    res = {'groups': {}}
    for mod in sorted(mods):
        m = GROUP.match(mod)
        if not m or mods[mod].get('attributes', {}).get('blackbox'):
            continue
        sub = {n: mods[n] for n in subtree(mods, mod)}
        d, reached, total = depth(*flatten(sub, mod)[:2])
        res['groups'][mod] = dict(group=norm(mod), core=int(m.group(2)), stages=d, counted_outputs_reached=reached,
                                  counted_outputs=total)
    json.dump(res, open(os.path.join(out, 'latency.json'), 'w'), indent=1)
    print(json.dumps({'core%d %s' % (v['core'], v['group'].split('gen_operation_groups')[-1].split('.')[0]): v['stages']
                      for v in res['groups'].values()}))


if __name__ == '__main__':
    main()
