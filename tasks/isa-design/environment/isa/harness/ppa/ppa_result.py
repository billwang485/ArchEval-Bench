#!/usr/bin/env python3
"""Result of one part of ppa.sh: area of the part's top with its submodules (area report of the
flow), ABC's delays per module (abc_delays.py), and the part's structure.  ppa_result.py <part dir> <part> <rc> <seconds>

Structure, from the part's netlists as the flow writes them:
  - after elaboration (yosys-slang and proc, before any optimization): per module a hash of its structure
    (structure_hash; cells by type and parameters, an instance by its module's name, connected bit by bit,
    ports by name; the names of cells, nets and memories do not count), with the core index of module
    names normalized. Equal hashes for two core complexes mean the same circuit (modules, cells,
    connections). For the rest of the cluster see rest_structure. For every DMA engine instance, what each
    net on its ports connects to (engine_connections).
    Every FPU operation group (fpnew_opgroup_block) of a core complex is saved with its submodules
    (groups/*.json.gz), with its pipeline depth (latency.py), its ports (name: [direction, width]) and, for
    each bit of its hart_id_i, where that bit comes from through instance ports only (source_of). A group part
    saves its own netlist, with the flip-flops and latches on a path from a counted input to a counted output
    (latency.on_path) and its ports. In a core complex part and a group part, every instance of a cell that
    the flow does not synthesize from the design's RTL, by module (library_cells);
  - after mapping: per module, every flip-flop, latch and clock gate by the source of its clock (an input
    port of the module, a cell, a submodule's output, a constant), and every submodule's clock inputs by the
    same; and the flip-flops and latches of the part's top with all its submodules.
"""
import collections
import glob
import gzip
import hashlib
import json
import os
import re
import sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abc_delays import parse  # noqa: E402

CORE_INDEX = re.compile(r'gen_core\[\d+\]')
GROUP_TYPE = 'fpnew_opgroup_block$'


def norm(name):
    """A module's name with the core index normalized, to match it across core complexes and designs."""
    return CORE_INDEX.sub('gen_core[X]', name.lstrip('\\'))


def _h(*ints):
    return int.from_bytes(hashlib.blake2b(array('Q', ints).tobytes(), digest_size=8).digest(), 'little')


def _hs(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'little')


def module_hash(m, rounds=10, drop=frozenset()):
    """Hash of a module's structure (Weisfeiler-Lehman refinement of its cells and net bits): cells by type
    (an instance of a module by that module's name, core index normalized) and parameters, ports by name and
    direction, every connection bit by bit; names of cells and nets do not count. Bits in drop are left out."""
    MASK = (1 << 64) - 1
    if drop:
        m = dict(m, ports={p: dict(v, bits=[b for b in v['bits'] if b not in drop]) for p, v in m.get('ports', {}).items()},
                 cells={n: dict(c, connections={p: [b for b in bits if b not in drop] for p, bits in c.get('connections', {}).items()})
                        for n, c in m.get('cells', {}).items()})
    const = {}
    bit_lab = collections.defaultdict(int)
    for p, v in m.get('ports', {}).items():
        for i, b in enumerate(v['bits']):
            if isinstance(b, int):
                bit_lab[b] = (bit_lab[b] + _h(_hs(p.lstrip('\\')), i, _hs(v['direction']))) & MASK
    # A memory (MEMID of its ports and initializers) by what it is, not by its name: Yosys names the memories
    # it makes (proc_rom) with a global counter.
    mem = collections.defaultdict(list)
    for c in m.get('cells', {}).values():
        if 'MEMID' in c.get('parameters', {}):
            mem[c['parameters']['MEMID']].append((c['type'], sorted((k, str(v)) for k, v in c['parameters'].items() if k != 'MEMID')))
    for name, v in m.get('memories', {}).items():
        mem[name].append(('memory', sorted((k, str(x)) for k, x in v.items() if k != 'attributes')))
    mem_label = {k: '%016x' % _hs(repr(sorted(v))) for k, v in mem.items()}
    cells = []
    for c in m.get('cells', {}).values():
        params = sorted((k, mem_label.get(v, v) if k == 'MEMID' else str(v)) for k, v in c.get('parameters', {}).items())
        lab = _h(_hs(norm(c['type'])), _hs(repr(params)))
        conns = []
        for p in sorted(c.get('connections', {})):
            bits = c['connections'][p]
            ids = []
            for b in bits:
                if isinstance(b, int):
                    ids.append(b)
                    bit_lab.setdefault(b, 0)
                else:
                    ids.append(-1 - const.setdefault(b, len(const)))
            conns.append((_hs(p.lstrip('\\')), ids))
        cells.append([lab, conns])
    const_lab = {-1 - i: _hs('const:' + s) for s, i in const.items()}
    uses = collections.defaultdict(list)
    for ci, (_, conns) in enumerate(cells):
        for pi, (pn, ids) in enumerate(conns):
            for k, b in enumerate(ids):
                if b >= 0:
                    uses[b].append((ci, pn, k))
    for _ in range(rounds):
        lab_of = lambda b: bit_lab[b] if b >= 0 else const_lab[b]  # noqa: E731
        new_cells = []
        for lab, conns in cells:
            v = [lab]
            for pn, ids in conns:
                v.append(pn)
                v.extend(lab_of(b) for b in ids)
            new_cells.append(_h(*v))
        new_bits = {}
        for b, lab in bit_lab.items():
            u = sorted(_h(new_cells[ci], pn, k) for ci, pn, k in uses.get(b, ()))
            new_bits[b] = _h(lab, *u)
        for c, lab in zip(cells, new_cells):
            c[0] = lab
        bit_lab.update(new_bits)
    port_labs = sorted(_h(_hs(p.lstrip('\\')), *[bit_lab[b] if isinstance(b, int) else _hs('const:' + b) for b in v['bits']])
                       for p, v in m.get('ports', {}).items())
    return '%016x' % _h(len(cells), *sorted(c[0] for c in cells), *port_labs)


CORE_COMPLEX = 'snitch_cc$'


def rest_structure(mods):
    """Per module of the rest of the cluster (core complexes black boxes), its structure hash, where an input
    bit that reaches nothing or only core complex inputs (through ports and instances, no cell) is left out,
    and so is a constant on a core complex input; a core complex is known by its ports' names and
    directions. So a request type that a design widens may pass into the core complexes, or be tied off at
    them, with more bits than upstream's; any other change of the rest's cells or connections counts."""
    memo = {}

    def passing(name):
        """(port, bit index) of the module's inputs that reach nothing or only core complex inputs."""
        if name in memo:
            return memo[name]
        memo[name] = set()
        m = mods[name]
        if m.get('attributes', {}).get('blackbox'):
            if name.startswith(CORE_COMPLEX):
                memo[name] = {(p, i) for p, v in m['ports'].items() if v['direction'] == 'input' for i in range(len(v['bits']))}
            return memo[name]
        ok = collections.defaultdict(list)
        for c in m.get('cells', {}).values():
            dirs = c.get('port_directions', {})
            through = passing(c['type']) if c['type'] in mods else set()
            for p, bits in c.get('connections', {}).items():
                for i, b in enumerate(bits):
                    if isinstance(b, int):
                        ok[b].append(dirs.get(p) == 'input' and (p, i) in through)
        for p, v in m['ports'].items():
            if v['direction'] != 'input':
                for b in v['bits']:
                    if isinstance(b, int):
                        ok[b].append(False)
        memo[name] = {(p, i) for p, v in m['ports'].items() if v['direction'] == 'input'
                      for i, b in enumerate(v['bits']) if isinstance(b, int) and all(ok.get(b, ()))}
        return memo[name]
    out = {}
    for n, m in sorted(mods.items()):
        if n.startswith(CORE_COMPLEX) and m.get('attributes', {}).get('blackbox'):
            out[norm(n)] = '%016x' % _hs(repr(sorted((p.lstrip('\\'), v['direction']) for p, v in m['ports'].items())))
            continue
        if m.get('attributes', {}).get('blackbox'):
            out[norm(n)] = module_hash(m)
            continue
        cells, used = {}, set()
        for cn, c in m.get('cells', {}).items():
            through = passing(c['type']) if c['type'] in mods else set()
            conns = {p: [b for i, b in enumerate(bits) if isinstance(b, int) or (p, i) not in through]
                     for p, bits in c.get('connections', {}).items()}
            used.update(b for bits in conns.values() for b in bits if isinstance(b, int))
            cells[cn] = dict(c, connections=conns)
        used.update(b for v in m['ports'].values() if v['direction'] != 'input' for b in v['bits'] if isinstance(b, int))
        drop = {m['ports'][p]['bits'][i] for p, i in passing(n)}
        drop |= {b for v in m['ports'].values() if v['direction'] == 'input' for b in v['bits'] if isinstance(b, int) and b not in used}
        out[norm(n)] = module_hash(dict(m, cells=cells), drop=frozenset(b for b in drop if isinstance(b, int)))
    return out


ENGINE = 'idma_inst64_top$'


def engine_connections(mods):
    """Per DMA engine instance (idma_inst64_top; key: its parent module, core index normalized, and instance
    name): for every bit of every port of the engine, a hash of everything else the net it is on connects to
    in the parent module, each by cell type (an instance by its module's name), port and bit, the parent's
    ports by name and bit, a constant by its value."""
    out = {}
    for mn, m in sorted(mods.items()):
        engines = [(cn, c) for cn, c in m.get('cells', {}).items() if c['type'].startswith(ENGINE)]
        if not engines:
            continue
        conn = collections.defaultdict(list)
        for cn, c in m['cells'].items():
            t = c['type'] if c['type'].startswith('$') else c['type'].split('$')[0]
            for p, bits in c.get('connections', {}).items():
                for i, b in enumerate(bits):
                    if isinstance(b, int):
                        conn[b].append((cn, t, p, i))
        for p, v in m.get('ports', {}).items():
            for i, b in enumerate(v['bits']):
                if isinstance(b, int):
                    conn[b].append(('', 'port', p, i))
        for en, e in engines:
            pins = {}
            for p, bits in sorted(e.get('connections', {}).items()):
                for i, b in enumerate(bits):
                    sig = ('const', b) if not isinstance(b, int) else \
                        tuple(sorted((t, q, k) for cn, t, q, k in conn[b] if not (cn == en and q == p and k == i)))
                    pins['%s[%d]' % (p, i)] = '%016x' % _hs(repr(sig))
            out['%s|%s' % (norm(mn), en.lstrip('\\'))] = pins
    return out


def subtree(modules, top):
    """The names of a module and of every module below it."""
    seen, stack = set(), [top]
    while stack:
        t = stack.pop()
        if t in seen or t not in modules:
            continue
        seen.add(t)
        stack.extend(c['type'] for c in modules[t].get('cells', {}).values() if c['type'] in modules)
    return seen


def flatten(modules, top):
    """The top module with every submodule (one defined in modules, not a black box) inlined:
    (ports, cells, names); cells are (type, parameters, port directions, connections, path), names are
    (hierarchical net name, bits); bits are renumbered, constants kept as strings. Where a submodule has the
    same bit on several of its ports (an input passed straight to an output, as Yosys writes `assign o = i`),
    the parent's nets on those ports are one net; a net on an output the submodule drives with a constant is that
    constant."""
    counter = [0]
    cells, names = [], []
    up = {}

    def find(x):
        while isinstance(x, int) and x in up:
            x = up[x]
        return x

    def join(a, b):
        a, b = find(a), find(b)
        if a == b:
            return
        if isinstance(a, int):
            up[a] = b
        elif isinstance(b, int):
            up[b] = a

    def inline(mname, bitmap, prefix):
        m = modules[mname]

        def mp(b):
            if not isinstance(b, int):
                return b
            if b not in bitmap:
                counter[0] += 1
                bitmap[b] = counter[0]
            return bitmap[b]
        for cname, c in m.get('cells', {}).items():
            conns = {p: [mp(b) for b in bits] for p, bits in c.get('connections', {}).items()}
            child = modules.get(c['type'])
            if child is not None and not child.get('attributes', {}).get('blackbox'):
                cmap = {}
                for p, v in child.get('ports', {}).items():
                    for b, pb in zip(v['bits'], conns.get(p, [])):
                        if isinstance(b, int):
                            if b in cmap:
                                join(cmap[b], pb)
                            else:
                                cmap[b] = pb
                        elif isinstance(pb, int) and v['direction'] == 'output':
                            join(pb, b)  # the submodule drives a constant
                inline(c['type'], cmap, prefix + cname.lstrip('\\') + '.')
            else:
                pa = c.get('parameters', {})
                if 'MEMID' in pa:  # a memory is its instance's: the same name in two instances is two memories
                    pa = dict(pa, MEMID=prefix + str(pa['MEMID']))
                cells.append((c['type'], pa, c.get('port_directions', {}), conns, prefix + cname))
        for n, v in m.get('netnames', {}).items():
            names.append((prefix + n.lstrip('\\'), [mp(b) for b in v['bits']]))
        return mp
    top_map = {}
    mp = inline(top, top_map, '')
    ports = {p: dict(direction=v['direction'], bits=[find(mp(b)) for b in v['bits']])
             for p, v in modules[top].get('ports', {}).items()}
    if up:
        cells = [(t, pa, d, {p: [find(b) for b in bits] for p, bits in co.items()}, path) for t, pa, d, co, path in cells]
        names = [(n, [find(b) for b in bits]) for n, bits in names]
    return ports, cells, names


# Cells the flow does not synthesize from the design's RTL: modules it keeps as their own hierarchy or makes
# black boxes by name (yosys_synthesis.tcl: t:tc_clk*$*, t:tc_sram_impl$*, t:tc_sram_blackbox$*), the PDK's
# standard cells and memory macros, and any other black box or module the netlist does not define. ABC times
# no path through them.
FLOW_KEPT = ('tc_clk', 'tc_sram')
LIBRARY = ('sg13g2_', 'RM_IHPSG13_')


def library_cells(mods, top):
    """{module (core index normalized): {cell type (instance path stripped): count}} for every instance, in the
    modules of top's subtree, of a cell the flow does not synthesize from the design's RTL (FLOW_KEPT,
    LIBRARY, a black box, an undefined module)."""
    out = {}
    for n in sorted(subtree(mods, top)):
        m = mods[n]
        if m.get('attributes', {}).get('blackbox'):
            continue
        cnt = collections.Counter()
        for c in m.get('cells', {}).values():
            t = c['type']
            if t.startswith('$'):
                continue
            base = t.lstrip('\\').split('$')[0]
            a = mods[t].get('attributes', {}) if t in mods else None
            if a is None or a.get('blackbox') or a.get('whitebox') or a.get('lib_whitebox') \
                    or base.startswith(FLOW_KEPT + LIBRARY):
                cnt[base] += 1
        if cnt:
            out[norm(n)] = dict(sorted(cnt.items()))
    return out


def source_of(mods, top, module, port):
    """For each bit of port of the (one) instance of the uniquified module, where the bit comes from through
    instance port connections only: 'top:<port>[<bit>]' (an input of top), 'const:<value>', or
    'net:<module>' (a net of that module, core index normalized, that is not one of its inputs)."""
    parent = {}
    for n in subtree(mods, top):
        for cn, c in mods[n].get('cells', {}).items():
            if c['type'] in mods:
                parent[c['type']] = (n, cn)
    out = []
    for k0 in range(len(mods[module]['ports'][port]['bits'])):
        m, p, k, src = module, port, k0, None
        while src is None:
            if m == top:
                src = 'top:%s[%d]' % (p, k)
                break
            if m not in parent:
                src = 'none'
                break
            pm, cn = parent[m]
            conn = mods[pm]['cells'][cn]['connections'].get(p, [])
            if k >= len(conn):
                src = 'unconnected'
                break
            b = conn[k]
            if not isinstance(b, int):
                src = 'const:' + b
                break
            hit = next(((q, j) for q, v in sorted(mods[pm]['ports'].items()) if v['direction'] == 'input'
                        for j, x in enumerate(v['bits']) if x == b), None)
            if hit is None:
                src = 'net:' + norm(pm)
                break
            m, (p, k) = pm, hit
        out.append(src)
    return out


def port_widths(ports):
    return {p.lstrip('\\'): [v['direction'], len(v['bits'])] for p, v in sorted(ports.items())}


# ---------------------------------------------------------------------------------------------------------
# The mapped netlist: sequential cells and their clocks.

def liberty_cells(part_dir):
    """{cell: (kind, clock pins)} for the sequential standard cells of the flow's liberty: kind flop (ff),
    latch, or gate (a clock gate, statetable)."""
    out = {}
    for lib in glob.glob(os.path.join(part_dir, 'ihp13', 'pdk', 'ihp-sg13g2', 'libs.ref', 'sg13g2_stdcell', 'lib',
                                      'sg13g2_stdcell_typ_1p20V_25C.lib')):
        text = open(lib, errors='replace').read()
        for chunk in re.split(r'\n\s*cell\s*\(', text)[1:]:
            name = re.match(r'\s*"?(\w+)"?\s*\)', chunk).group(1)
            kind = re.search(r'\b(ff|latch|statetable)\s*\(', chunk)
            if not kind:
                continue
            pins = set(p.strip("' !") for p in re.findall(r'(?:clocked_on|enable)\s*:\s*"([^"]+)"', chunk))
            pins |= set(re.findall(r'pin\s*\(\s*"?(\w+)"?\s*\)\s*\{[^{}]*?\bclock\s*:\s*true', chunk))
            out[name] = ({'ff': 'flop', 'latch': 'latch', 'statetable': 'gate'}[kind.group(1)], sorted(pins))
    return out


def cell_base(t):
    return re.sub(r'_\d+$', '', t) if t.startswith('sg13g2_') else t.split('$')[0].lstrip('\\')


def clocking(design, seq):
    """Per module of the mapped netlist: Counter of (what is clocked, source of its clock). What is clocked:
    flop, latch or gate (a standard cell), or <submodule>.<port> for a submodule's input that clocks something
    in it. Source: port:<name> (an input port of the module), cell:<type>, out:<submodule>.<port>, const, none."""
    mods = design['modules']
    user = {n for n, m in mods.items() if not m.get('attributes', {}).get('blackbox') and n not in seq}
    clock_inputs = {}

    def analyse(name):
        m = mods[name]
        drivers, inputs = {}, {}
        for p, v in m.get('ports', {}).items():
            if v['direction'] == 'input':
                for b in v['bits']:
                    if isinstance(b, int):
                        inputs[b] = p.lstrip('\\')
        for c in m.get('cells', {}).values():
            dirs = c.get('port_directions', {})
            for p, bits in c.get('connections', {}).items():
                if dirs.get(p) == 'output':
                    for b in bits:
                        if isinstance(b, int):
                            drivers[b] = ('cell:' + cell_base(c['type'])) if c['type'] not in user else \
                                ('out:%s.%s' % (cell_base(c['type']), p))

        def source(bits):
            out = set()
            for b in bits:
                if not isinstance(b, int):
                    out.add('const')
                elif b in inputs:
                    out.add('port:' + inputs[b])
                else:
                    out.add(drivers.get(b, 'none'))
            return '|'.join(sorted(out))
        return source, inputs

    def visit(name):
        if name in clock_inputs:
            return clock_inputs[name]
        clock_inputs[name] = set()
        source, inputs = analyse(name)
        count, clocked = collections.Counter(), set()
        for c in mods[name].get('cells', {}).values():
            t = c['type']
            if t in seq:
                kind, pins = seq[t]
                for p in pins:
                    if p in c.get('connections', {}):
                        s = source(c['connections'][p])
                        count[(kind, s)] += 1
                        clocked.update(x[5:] for x in s.split('|') if x.startswith('port:'))
            elif t in user:
                for p in visit(t)[0]:
                    s = source(c['connections'].get(p, []))
                    count[('%s.%s' % (cell_base(t), p), s)] += 1
                    clocked.update(x[5:] for x in s.split('|') if x.startswith('port:'))
        clock_inputs[name] = (clocked, count)
        return clock_inputs[name]
    out = {}
    for n in sorted(user):
        out[norm(n)] = {'%s|%s' % k: v for k, v in sorted(visit(n)[1].items())}
    return out


def sequential_total(design, seq, top):
    """Flip-flops and latches of a module with all its submodules (instances counted)."""
    mods = design['modules']
    memo = {}

    def total(n):
        if n in memo:
            return memo[n]
        memo[n] = 0
        s = 0
        for c in mods[n].get('cells', {}).values():
            if c['type'] in seq:
                s += seq[c['type']][0] in ('flop', 'latch')
            elif c['type'] in mods and not mods[c['type']].get('attributes', {}).get('blackbox'):
                s += total(c['type'])
        memo[n] = s
        return s
    return total(top) if top in mods else None


def load_json(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt') as f:
        return json.load(f)


def save_json(obj, path):
    with gzip.open(path, 'wt', compresslevel=3) as f:
        json.dump(obj, f)


def main():
    d, part, rc, secs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    res = dict(part=part, rc=rc, seconds=secs, area_um2=None, top=None, delays=[])
    rpt = glob.glob(os.path.join(d, 'yosys', 'reports', '*_area.rpt'))
    if rpt:
        m = re.findall(r"Chip area for (?:top )?module '\\?([^']+)': ([0-9.]+)", open(rpt[0]).read())
        if m:
            res['top'], res['area_um2'] = m[-1][0], float(m[-1][1])
    # Flip-flops and latches per module, counted in each module's own section of the area report (cells
    # of that module itself, not of its kept submodules).
    FF = re.compile(r'^\s*(\d+)\s+\S+\s+(sg13g2_(?:dfrbp|dfrbpq|sdfbbp|dlh|dll|dfrbpq_2)\S*)\s*$')
    if rpt:
        ffs, mod = {}, None
        for line in open(rpt[0], errors='replace'):
            h = re.match(r"^=== (.+) ===$", line.strip())
            if h:
                mod = h.group(1).lstrip('\\')
                ffs.setdefault(mod, 0)
                continue
            f = FF.match(line)
            if f and mod is not None:
                ffs[mod] += int(f.group(1))
        res['flip_flops'] = ffs
        if res['top'] in ffs:
            res['top_flip_flops'] = ffs[res['top']]
    # Cells with no area: every instantiated cell type that is neither a standard cell or memory macro of
    # the PDK nor a module defined in the netlist (black boxes, and modules the flow's
    # --ignore-unknown-modules let through undefined). Counted by type, the instance path stripped.
    net = glob.glob(os.path.join(d, 'yosys', 'out', '*_yosys.v'))
    if net:
        defined, used = set(), {}
        ident = r'(\\\S+|[A-Za-z_][A-Za-z0-9_$]*)'
        mod_re = re.compile(r'^\s*module\s+' + ident)
        inst_re = re.compile(r'^\s*' + ident + r'\s+' + ident + r'\s*\(')
        for line in open(net[0], errors='replace'):
            m = mod_re.match(line)
            if m:
                defined.add(m.group(1).lstrip('\\'))
                continue
            m = inst_re.match(line)
            if m and m.group(1) not in ('module', 'input', 'output', 'inout', 'wire', 'reg', 'assign'):
                t = m.group(1).lstrip('\\')
                used[t] = used.get(t, 0) + 1
        bb = {}
        for t, n in used.items():
            if t in defined or t.startswith('sg13g2_') or t.startswith('RM_IHPSG13_'):
                continue
            base = t.split('$')[0]
            bb[base] = bb.get(base, 0) + n
        res['no_area_cells'] = bb
    # Structural fingerprint before technology mapping (generic cells by type, instance indices of the
    # cores normalized).
    gen = glob.glob(os.path.join(d, 'yosys', 'reports', '*_generic.json'))
    if gen:
        des = json.load(open(gen[0]))['design']
        cells = {}
        for t, n in des['num_cells_by_type'].items():
            t = norm(t)
            cells[t] = cells.get(t, 0) + n
        key = json.dumps({'cells': cells, 'w': des['num_wire_bits'], 'p': des['num_port_bits'],
                          'm': des['num_memory_bits']}, sort_keys=True)
        res['fingerprint'] = hashlib.sha256(key.encode()).hexdigest()
        res['cells_fingerprint'] = hashlib.sha256(json.dumps(cells, sort_keys=True).encode()).hexdigest()
    # The netlist after elaboration: every module's structure; the FPU operation groups.
    elab = glob.glob(os.path.join(d, 'yosys', 'tmp', '*_elaborated.json')) or glob.glob(os.path.join(d, 'save', '*_elaborated.json.gz'))
    if elab:
        mods = load_json(elab[0])['modules']
        res['structure'] = rest_structure(mods) if part == 'rest' else {norm(n): module_hash(m) for n, m in sorted(mods.items())}
        res['structure_hash'] = hashlib.sha256(json.dumps(sorted(res['structure'].items())).encode()).hexdigest()
        res['engine_connections'] = engine_connections(mods)
        groups = sorted(n for n in mods if n.startswith(GROUP_TYPE) and not mods[n].get('attributes', {}).get('blackbox'))
        top = res['top'] if res['top'] in mods else None
        if part.startswith('core'):
            from latency import depth  # noqa: E402
            os.makedirs(os.path.join(d, 'groups'), exist_ok=True)
            res['groups'] = {}
            for k, g in enumerate(groups):
                sub = {n: mods[n] for n in subtree(mods, g)}
                f = 'groups/g%d.json.gz' % k
                save_json({'top': g, 'modules': sub}, os.path.join(d, f))
                ports, cells, _ = flatten(sub, g)
                st, reached, total = depth(ports, cells)
                hart = source_of(mods, top, g, 'hart_id_i') if top and 'hart_id_i' in mods[g]['ports'] else None
                res['groups'][norm(g)] = dict(module=g, file=f, stages=st, counted_outputs_reached=reached,
                                              counted_outputs=total, ports=port_widths(mods[g]['ports']),
                                              hart_id_source=hart)
            if top:
                res['library_cells'] = library_cells(mods, top)
        elif top and top.startswith(GROUP_TYPE):
            from latency import on_path  # noqa: E402
            save_json({'top': top, 'modules': mods}, os.path.join(d, 'group.json.gz'))
            ports, cells, _ = flatten(mods, top)
            res['ports'] = port_widths(mods[top]['ports'])
            res['on_path'] = on_path(ports, cells)
            res['library_cells'] = library_cells(mods, top)
    # The mapped netlist: clocks of the sequential cells; the top's flip-flops and latches with its submodules.
    final = glob.glob(os.path.join(d, 'yosys', 'out', '*_final.json')) or glob.glob(os.path.join(d, 'save', '*_final.json.gz'))
    if final:
        seq = liberty_cells(d)
        design = load_json(final[0])
        res['clocking'] = clocking(design, seq)
        top = '\\' + res['top'] if res['top'] and '\\' + res['top'] in design['modules'] else res['top']
        res['top_sequential_all'] = sequential_total(design, seq, top) if top else None
    log = os.path.join(d, 'yosys.log')
    if os.path.exists(log):
        res['delays'] = [dict(module=mod, final_ps=f, mapped_ps=mp) for f, mp, mod in sorted(parse(log), reverse=True)]
        res['max_final_ps'] = res['delays'][0]['final_ps'] if res['delays'] else None
    print(json.dumps(res))


if __name__ == '__main__':
    main()
