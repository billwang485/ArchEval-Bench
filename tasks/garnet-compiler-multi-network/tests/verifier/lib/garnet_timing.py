#!/usr/bin/env python3
"""Configuration-aware timing check for Garnet (Onyx, dense-only, 32x16) designs.

Invocation: <toolchain python> garnet_timing.py BIN, with cwd = a copy of the toolchain's garnet
directory and PIPELINED / IO_DELAY unset (the setting of `python -m archipelago.sta -a BIN`).
Python 3.8; pythunder, pycyclone and archipelago are imported from the running interpreter.

Output: the last line of stdout is one JSON object with
  default_mhz        archipelago.sta.main() on BIN, as it computes it
  mode_aware_mhz     the same loaders + construct_graph + sta, after the path-break flag changes
                     below and recut_cycles
  critical_path_ps   critical path of the mode-aware analysis
  bypass_pe_inputs   routed PE input ports whose configured register mode is BYPASS
  chain_mems         MEM tiles configured with mode = 0 (UB) and chain_en = 1
  combinational_cycles  strongly connected components that still contain a cycle after the cuts of
                     recut_cycles steps 1 and 2: loops without a register
  removed_cycles     edges cut only to make those components acyclic; 0 when combinational_cycles is 0
and diagnostic fields. Exit 0 when the analysis completed; exit 2 when the analysis failed (the
JSON then carries "error").

Path-break flags changed after construct_graph (edges change only in recut_cycles):
  * PE tile, port PE_input_width_16/17_num_k (k = 0,1,2 -> rega/regb/regc) or
    PE_input_width_1_num_k (-> regd/rege/regf): not a path break iff its configured register mode
    is BYPASS (Mode_t value 2), except a 1-bit input whose constant override
    PE_input_width_1_num_k_reg_sel is 1.
  * MEM tile whose instance name does not contain 'rom_', ports MEM_input_width_16/17_num_0/1:
    not a path break iff chain_en = 1 and mode = 0 (UB).
All other ports keep the flags set by construct_graph.

Configuration source: the bitstream when one is found (see locate_bitstream), else design_top.json.
  Bitstream: lines 'AAAAAAAA DDDDDDDD', last write per address wins;
    addr[15:0] = x<<8|y, addr[23:16] = feature, addr[31:24] = register.
  PE core: feature 0; registers 0, 1 (32 b), 2 (31 b);
    CONFIG_SPACE[84:0] = {reg2[20:0], reg1, reg0}; inst[83:0] = CONFIG_SPACE[84:1];
    rega = inst[22:21], regb = inst[40:39], regc = inst[58:57], regd = inst[76:75],
    rege = inst[79:78], regf = inst[82:81];
    1-bit constant overrides PE_input_width_1_num_0/1/2_reg_sel = reg2 bits 21/23/25.
    These constants must agree with garnet_pe_mul_table.json (searched next to this file and in
    ../tools/bitstream_decode/), else the analysis fails.
  MEM core: feature 0; chain_en = register 0x19 bit 19; mode = register 0x2e bit 7.
  design_top.json: the 84-bit coreir.const on the `inst` port of each top-level global.PE instance;
    cgralib.Mem metadata config chain_en, and mode = 1 iff metadata mode is 'sram'.
"""
import argparse
import collections
import contextlib
import io
import json
import os
import re
import sys
import traceback

TOOL = 'garnet_timing/1'

# --- PE core (checked against garnet_pe_mul_table.json when found) -----------------------------------
PE_CORE_FEATURE = 0
PE_REG_WIDTH = {0: 32, 1: 32, 2: 31}
CONFIG_SPACE_WORDS = [(0, 0, 31), (1, 32, 63), (2, 64, 84)]       # (reg, lo, hi) of CONFIG_SPACE[84:0]
MODE_VALUES = {'CONST': 0, 'BYPASS': 2, 'DELAY': 3}
MODE_BYPASS = MODE_VALUES['BYPASS']
MODE_NAMES = {0: 'CONST', 1: 'INVALID1', 2: 'BYPASS', 3: 'DELAY'}
INST_MODE_FIELDS = {'rega': (21, 23), 'regb': (39, 41), 'regc': (57, 59),
                    'regd': (75, 77), 'rege': (78, 80), 'regf': (81, 83)}
BIT_REG_SEL = {'regd': ('PE_input_width_1_num_0_reg_sel', 21),
               'rege': ('PE_input_width_1_num_1_reg_sel', 23),
               'regf': ('PE_input_width_1_num_2_reg_sel', 25)}
PE_PORT_TO_REG = {}
for _w in (16, 17):
    for _k, _r in enumerate(('rega', 'regb', 'regc')):
        PE_PORT_TO_REG['PE_input_width_%d_num_%d' % (_w, _k)] = _r
for _k, _r in enumerate(('regd', 'rege', 'regf')):
    PE_PORT_TO_REG['PE_input_width_1_num_%d' % _k] = _r

# --- MEM core (not in the PE table) ---------------------------------------------------------------
MEM_CORE_FEATURE = 0
MEM_CHAIN_REG, MEM_CHAIN_BIT = 0x19, 19
MEM_MODE_REG, MEM_MODE_BIT = 0x2e, 7
MEM_CHAIN_PORTS = ('MEM_input_width_16_num_0', 'MEM_input_width_16_num_1',
                   'MEM_input_width_17_num_0', 'MEM_input_width_17_num_1')

LINE_RE = re.compile(r'^([0-9A-Fa-f]{8})\s+([0-9A-Fa-f]{8})$')
TABLE_NAME = 'garnet_pe_mul_table.json'


def cfg_addr(x, y, feature, reg):
    return ((reg & 0xFF) << 24) | ((feature & 0xFF) << 16) | ((x & 0xFF) << 8) | (y & 0xFF)


# ----------------------------------------------------------------------------------------------
# Decoder table consistency
# ----------------------------------------------------------------------------------------------
def find_table(explicit=None):
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [explicit] if explicit else []
    cands += [os.path.join(here, TABLE_NAME),
              os.path.join(here, '..', 'tools', 'bitstream_decode', TABLE_NAME),
              os.path.join(here, 'tools', 'bitstream_decode', TABLE_NAME)]
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    return None


def check_table(path):
    """Return the list of disagreements between the decoder table and the constants of this module."""
    with open(path) as f:
        t = json.load(f)
    bad = []
    a = t['config_address']
    if (a['tile_id_bits'], a['feature_bits'], a['reg_bits']) != ([0, 16], [16, 24], [24, 32]):
        bad.append('config_address %r' % a)
    if t['pe_tile']['core_feature'] != PE_CORE_FEATURE:
        bad.append('pe core_feature %r' % t['pe_tile']['core_feature'])
    widths = {int(k): v['width'] for k, v in t['pe_core_regs'].items()}
    if widths != PE_REG_WIDTH:
        bad.append('pe_core_regs widths %r' % widths)
    words = [tuple(w) for w in t['config_space']['words']]
    if words != CONFIG_SPACE_WORDS or t['config_space']['width'] != 85:
        bad.append('config_space %r' % t['config_space'])
    for k, (lo, hi) in INST_MODE_FIELDS.items():
        if tuple(t['inst_layout'][k]) != (lo, hi):
            bad.append('inst_layout %s %r' % (k, t['inst_layout'][k]))
    if t['enums']['Mode_t']['values'] != MODE_VALUES:
        bad.append('Mode_t %r' % t['enums']['Mode_t']['values'])
    fields2 = t['pe_core_regs']['2']['fields']
    for reg, (name, bit) in BIT_REG_SEL.items():
        if tuple(fields2.get(name, ())) != (bit, bit + 1):
            bad.append('%s %r' % (name, fields2.get(name)))
    if tuple(fields2.get('CONFIG_SPACE_2', ())) != (0, 21):
        bad.append('CONFIG_SPACE_2 %r' % fields2.get('CONFIG_SPACE_2'))
    return bad


# ----------------------------------------------------------------------------------------------
# Configuration decoders
# ----------------------------------------------------------------------------------------------
def load_bitstream(path):
    cfg, errors = {}, []
    with open(path, 'rb') as f:
        text = f.read().decode('ascii', errors='replace')
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        m = LINE_RE.match(s)
        if not m:
            errors.append('line %d: %r' % (i, s[:60]))
            continue
        cfg[int(m.group(1), 16)] = int(m.group(2), 16)
    return cfg, errors


def decode_inst(inst):
    return {k: (inst >> lo) & ((1 << (hi - lo)) - 1) for k, (lo, hi) in INST_MODE_FIELDS.items()}


def pe_from_words(words):
    regs = {r: words.get(r, 0) & ((1 << w) - 1) for r, w in PE_REG_WIDTH.items()}
    cs = 0
    for r, lo, hi in CONFIG_SPACE_WORDS:
        cs |= (regs[r] & ((1 << (hi - lo + 1)) - 1)) << lo
    inst = cs >> 1
    return {'inst': inst, 'modes': decode_inst(inst),
            'bit_reg_sel': {reg: (regs[2] >> bit) & 1 for reg, (_n, bit) in BIT_REG_SEL.items()}}


class BitstreamConfig(object):
    def __init__(self, path):
        self.path = path
        self.cfg, self.errors = load_bitstream(path)

    def pe(self, x, y):
        return pe_from_words({r: self.cfg.get(cfg_addr(x, y, PE_CORE_FEATURE, r), 0) for r in PE_REG_WIDTH})

    def mem(self, x, y):
        return {'chain_en': (self.cfg.get(cfg_addr(x, y, MEM_CORE_FEATURE, MEM_CHAIN_REG), 0) >> MEM_CHAIN_BIT) & 1,
                'mode': (self.cfg.get(cfg_addr(x, y, MEM_CORE_FEATURE, MEM_MODE_REG), 0) >> MEM_MODE_BIT) & 1}


def _int_bounded(text):
    """json parse_int for the submitted files: an integer of more than 30 digits is refused unconverted
    (check 1 already refuses such a file; garnet_verify.bounded_int)."""
    if len(text.lstrip('-')) > 30:
        raise ValueError('an integer of more than 30 digits')
    return int(text)


class DesignTopConfig(object):
    """PE instructions and MEM chain_en of the top-level instances of design_top.json."""

    def __init__(self, path):
        with open(path) as f:
            d = json.load(f, parse_int=_int_bounded)
        top_ns, top_mod = d['top'].split('.', 1)
        mod = d['namespaces'][top_ns]['modules'][top_mod]
        insts = mod.get('instances', {})
        peers = collections.defaultdict(list)
        for a, b in mod.get('connections', []):
            peers[a].append(b)
            peers[b].append(a)
        self.pe_by_name, self.mem_by_name = {}, {}
        for name, v in insts.items():
            ref = v.get('modref') or v.get('genref')
            if ref == 'global.PE':
                for other in peers.get(name + '.inst', []):
                    cv = insts.get(other.split('.')[0], {})
                    if cv.get('genref') == 'coreir.const':
                        inst = int(str(cv['modargs']['value'][1]).split("'h")[1], 16)
                        self.pe_by_name[name] = {'inst': inst, 'modes': decode_inst(inst),
                                                 'bit_reg_sel': {k: 0 for k in BIT_REG_SEL}}
            elif ref == 'cgralib.Mem':
                md = v.get('metadata') or {}
                conf = md.get('config', {}) if isinstance(md, dict) else {}
                chain = conf.get('chain_en', 0) if isinstance(conf, dict) else 0
                if isinstance(conf, dict):
                    for val in conf.values():
                        if isinstance(val, dict) and 'chain_en' in val:
                            chain = val['chain_en']
                if isinstance(chain, list):
                    chain = chain[0] if chain else 0
                mode = 1 if (isinstance(md, dict) and md.get('mode') == 'sram') else 0
                self.mem_by_name[name] = {'chain_en': 1 if chain else 0, 'mode': mode}

    def bind(self, id_to_name):
        self.id_to_name = id_to_name
        return self

    def pe(self, tile):
        return self.pe_by_name.get(self.id_to_name.get(tile.tile_id))

    def mem(self, tile):
        return self.mem_by_name.get(self.id_to_name.get(tile.tile_id))


# ----------------------------------------------------------------------------------------------
# Timing with archipelago
# ----------------------------------------------------------------------------------------------
def _parse_sta_output(text):
    out = {}
    m = re.findall(r'Maximum clock frequency:\s*([0-9.]+)\s*MHz', text)
    if m:
        out['mhz'] = int(float(m[-1]))
    m = re.findall(r'Critical Path:\s*([0-9.]+)\s*ps', text)
    if m:
        out['critical_path_ps'] = round(float(m[-1]), 2)
    for key in ('Glbs', 'PEs', 'Mems', 'Rmux'):
        m = re.findall(r'^\s*%s:\s*([0-9]+)\s*$' % key, text, re.M)
        if m:
            out[key.lower()] = int(m[-1])
    return out


def run_default_main(bin_dir):
    """archipelago.sta.main() as `python -m archipelago.sta -a BIN` runs it."""
    import archipelago.sta as sta_mod
    saved = sys.argv
    sys.argv = ['archipelago.sta', '-a', bin_dir]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mhz = sta_mod.main()
    finally:
        sys.argv = saved
    res = _parse_sta_output(buf.getvalue())
    res['mhz'] = int(mhz)
    return res


def build_graph(bin_dir, sparse=False):
    """The loading and construct_graph(...) call of archipelago.sta.main(), returning the graph."""
    import pythunder
    from pycyclone.io import load_placement
    from archipelago.io import load_routing_result
    from archipelago.pnr_graph import construct_graph
    import archipelago.sta as sta_mod

    packed = os.path.join(bin_dir, 'design.packed')
    netlist, _buses = pythunder.io.load_netlist(packed)
    id_file = os.path.join(bin_dir, 'design.id_to_name')
    if os.path.isfile(id_file):
        id_to_name = sta_mod.load_id_to_name(id_file)
    else:
        id_to_name = pythunder.io.load_id_to_name(packed)
    placement = load_placement(os.path.join(bin_dir, 'design.place'))
    routing = load_routing_result(os.path.join(bin_dir, 'design.route'))
    if 'PIPELINED' in os.environ and os.environ['PIPELINED'].isnumeric():
        pe_latency = int(os.environ['PIPELINED'])
    else:
        pe_latency = 1
    io_cycles = 0 if ('IO_DELAY' in os.environ and os.environ['IO_DELAY'] == '0') else 1
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        graph = construct_graph(placement, routing, id_to_name, netlist, pe_latency, 0, io_cycles, sparse)
    return graph, id_to_name


def run_sta(graph):
    import archipelago.sta as sta_mod
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mhz, crit_path, _nodes = sta_mod.sta(graph)
    res = _parse_sta_output(buf.getvalue())
    res['mhz'] = int(mhz)
    res['critical_tiles'] = ['%s@(%d,%d)' % (n.tile_id, n.x, n.y) for n, _t in crit_path
                             if n is not None and n.__class__.__name__ == 'TileNode']
    return res


def apply_mode_aware_flags(graph, id_to_name, pe_cfg, mem_cfg):
    """Change only TileNode.input_port_break_path. pe_cfg(tile) / mem_cfg(tile) -> dict or None."""
    from archipelago.pnr_graph import TileType
    rep = collections.OrderedDict()
    rep['bypass_pe_inputs'] = 0
    rep['bypass_pe_tiles'] = 0
    rep['chain_mems'] = 0
    rep['chain_ports'] = 0
    rep['bit_inputs_const_override'] = 0
    rep['pe_tiles'] = 0
    rep['pe_tiles_without_config'] = 0
    rep['mem_tiles'] = 0
    modes_seen = collections.Counter()
    ex_bypass, ex_chain = [], []
    for tile in graph.get_tiles():
        if tile.tile_type == TileType.PE:
            rep['pe_tiles'] += 1
            cfg = pe_cfg(tile)
            if cfg is None:
                rep['pe_tiles_without_config'] += 1
                continue
            changed = False
            for port in list(tile.input_port_break_path):
                reg = PE_PORT_TO_REG.get(port)
                if reg is None:
                    continue                      # ports without a PE register mode (PondTop_*) keep their flags
                mode = cfg['modes'][reg]
                modes_seen[MODE_NAMES.get(mode, str(mode))] += 1
                if mode != MODE_BYPASS:
                    continue
                if reg in BIT_REG_SEL and cfg['bit_reg_sel'][reg]:
                    rep['bit_inputs_const_override'] += 1
                    continue
                tile.input_port_break_path[port] = False
                rep['bypass_pe_inputs'] += 1
                changed = True
                if len(ex_bypass) < 10:
                    ex_bypass.append('%s@(%d,%d).%s' % (tile.tile_id, tile.x, tile.y, port))
            rep['bypass_pe_tiles'] += int(changed)
        elif tile.tile_type == TileType.MEM:
            rep['mem_tiles'] += 1
            if 'rom_' in str(id_to_name.get(tile.tile_id, '')):
                continue                          # MEM tiles named rom_* keep their flags
            cfg = mem_cfg(tile)
            if cfg is None or cfg['chain_en'] != 1 or cfg['mode'] != 0:
                continue
            rep['chain_mems'] += 1
            for port in list(tile.input_port_break_path):
                if port in MEM_CHAIN_PORTS:
                    tile.input_port_break_path[port] = False
                    rep['chain_ports'] += 1
                    if len(ex_chain) < 10:
                        ex_chain.append('%s@(%d,%d).%s' % (tile.tile_id, tile.x, tile.y, port))
    rep['routed_pe_input_modes'] = dict(modes_seen)
    rep['bypass_examples'] = ex_bypass
    rep['chain_examples'] = ex_chain
    return rep


def _breaking(u, v):
    """True if edge u->v enters a tile through a path-break input (or a port without a flag)."""
    if v.__class__.__name__ != 'TileNode':
        return False
    port = getattr(u, 'port', None)
    flags = v.input_port_break_path
    if port not in flags:
        return True
    return bool(flags[port])


def _flush_or_pond_output(u, v):
    """Edges cut in recut_cycles step 2: into a flush input of a tile, and from a tile to a PondTop_output port."""
    if v.__class__.__name__ == 'TileNode' and 'flush' in str(getattr(u, 'port', '')):
        return True
    if u.__class__.__name__ == 'TileNode' and 'PondTop_output' in str(getattr(v, 'port', '')):
        return True
    return False


def _cyclic_components(nodes, edges):
    """Strongly connected components that contain a cycle (iterative Tarjan)."""
    adj = collections.defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
    index, low, onstack, stack, comps = {}, {}, set(), [], []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        onstack.add(root)
        work = [(root, iter(adj.get(root, ())))]
        while work:
            node, it = work[-1]
            pushed = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    onstack.add(nxt)
                    work.append((nxt, iter(adj.get(nxt, ()))))
                    pushed = True
                    break
                if nxt in onstack:
                    low[node] = min(low[node], index[nxt])
            if pushed:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    w = stack.pop()
                    onstack.discard(w)
                    comp.append(w)
                    if w is node:
                        break
                if len(comp) > 1 or node in adj.get(node, ()):
                    comps.append(comp)
    return comps


def _cut_back_edges(graph):
    """Remove the back edges of a depth-first search over all nodes; the graph is then acyclic."""
    adj = collections.defaultdict(list)
    for u, v in graph.edges:
        adj[u].append(v)
    state, back = {}, []           # state: 1 = on the DFS stack, 2 = finished
    for root in list(graph.nodes):
        if root in state:
            continue
        state[root] = 1
        work = [(root, iter(adj.get(root, ())))]
        while work:
            node, it = work[-1]
            pushed = False
            for nxt in it:
                st = state.get(nxt)
                if st is None:
                    state[nxt] = 1
                    work.append((nxt, iter(adj.get(nxt, ()))))
                    pushed = True
                    break
                if st == 1:
                    back.append((node, nxt))
            if not pushed:
                state[node] = 2
                work.pop()
    for edge in back:
        graph.remove_edge(edge)
    return back


def _tiles(nodes):
    return sorted('%s@(%d,%d)' % (n.tile_id, n.x, n.y) for n in nodes if n.__class__.__name__ == 'TileNode')


def _cut_in_cycles(graph, predicate):
    """Remove the edges of cyclic components that satisfy predicate(u, v); return them."""
    comps = _cyclic_components(graph.nodes, graph.edges)
    member = {}
    for i, comp in enumerate(comps):
        for n in comp:
            member[n] = i
    cut = [(u, v) for u, v in list(graph.edges) if u in member and member[u] == member.get(v) and predicate(u, v)]
    for edge in cut:
        graph.remove_edge(edge)
    return cut


def _source_orphans(graph, cut):
    """Give every routing node that has no source edge after the edges in `cut` were removed a
    stand-in source TileNode of the same kind ('<kind>~source~<n>', no inputs); return the count."""
    from archipelago.pnr_graph import TileNode
    parents = {}
    for u, v in cut:
        parents.setdefault(v, u)
    has_source = set(v for _u, v in graph.edges)
    added = 0
    for node in list(graph.nodes):
        if node in has_source or node.__class__.__name__ == 'TileNode':
            continue
        if not any(node is v for _u, v in cut):
            continue
        u = parents[node]
        kind = u.tile_id[0] if u.__class__.__name__ == 'TileNode' else 'p'
        stand_in = TileNode(node.x, node.y, '%s~source~%d' % (kind, added), getattr(u, 'kernel', None))
        graph.add_node(stand_in)
        graph.add_edge(stand_in, node)
        added += 1
    return added


def recut_cycles(graph):
    """Restore the edges removed by construct_graph and cut every cycle again.

    Inside each strongly connected component that contains a cycle, edges are cut:
      1. into a tile input that is a path break;
      2. where cycles remain, into a MEM/Pond flush input, and from a tile to a PondTop_output port
         (such a port gets a stand-in source tile of the same kind, see _source_orphans).
    Each component still cyclic after that is counted in combinational_cycles and cut at depth-first
    back edges (removed_cycles).
    """
    restored = list(getattr(graph, 'removed_edges', []))
    for u, v in restored:
        graph.add_edge(u, v)
    graph.removed_edges = []
    graph.update_sources_and_sinks()
    at_breaks = _cut_in_cycles(graph, _breaking)
    registered = _cut_in_cycles(graph, _flush_or_pond_output)
    loops = _cyclic_components(graph.nodes, graph.edges)
    forced = _cut_back_edges(graph) if loops else []
    stand_ins = _source_orphans(graph, registered + forced)
    graph.update_sources_and_sinks()
    return {'construct_graph_removed_edges': len(restored),
            'cycle_cuts_at_path_breaks': len(at_breaks),
            'cycle_cuts_flush_or_pond_output': len(registered),
            'stand_in_sources': stand_ins,
            'combinational_cycles': len(loops),
            'combinational_cycle_examples': [{'nodes': len(c), 'tiles': _tiles(c)[:20]} for c in loops[:10]],
            'removed_cycles': len(forced),
            'removed_cycle_examples': ['%s -> %s' % (u, v) for u, v in forced[:10]]}


def locate_bitstream(bin_dir, explicit=None):
    """--bitstream if given, else the only *.bs file in BIN; with several *.bs files, the one named by
    BIN/design_meta.json testing.bitstream; None when BIN has no *.bs file."""
    if explicit:
        if not os.path.isfile(explicit):
            raise RuntimeError('bitstream %s not found' % explicit)
        return explicit
    found = sorted(p for p in os.listdir(bin_dir) if p.endswith('.bs') and os.path.isfile(os.path.join(bin_dir, p)))
    if len(found) == 1:
        return os.path.join(bin_dir, found[0])
    if not found:
        return None
    try:
        with open(os.path.join(bin_dir, 'design_meta.json')) as f:
            name = os.path.basename(json.load(f, parse_int=_int_bounded)['testing']['bitstream'])
    except (OSError, ValueError, KeyError, TypeError):
        name = None
    if name in found:
        return os.path.join(bin_dir, name)
    raise RuntimeError('several bitstreams in %s (%s); pass --bitstream' % (bin_dir, found))


def analyze(bin_dir, bitstream=None, config_source='auto', table=None, run_main=True, crosscheck=True):
    res = collections.OrderedDict()
    res['tool'] = TOOL
    res['bin'] = os.path.abspath(bin_dir)
    warnings = []

    table_path = find_table(table)
    res['decoder_table'] = table_path
    if table_path:
        bad = check_table(table_path)
        if bad:
            raise RuntimeError('decoder table disagrees with garnet_timing constants: %s' % bad)
    else:
        warnings.append('decoder table %s not found; using built-in constants' % TABLE_NAME)

    bs_path = locate_bitstream(bin_dir, bitstream)
    dt_path = os.path.join(bin_dir, 'design_top.json')
    if config_source == 'auto':
        config_source = 'bitstream' if bs_path else 'design_top'
    if config_source == 'bitstream' and not bs_path:
        raise RuntimeError('no bitstream found in %s' % bin_dir)
    if config_source == 'design_top' and not os.path.isfile(dt_path):
        raise RuntimeError('no design_top.json in %s' % bin_dir)
    res['config_source'] = config_source
    res['bitstream'] = bs_path

    bs = BitstreamConfig(bs_path) if bs_path else None
    if bs is not None and bs.errors:
        raise RuntimeError('bitstream not canonical (every line must be AAAAAAAA DDDDDDDD): %s' % bs.errors[:3])

    if run_main:
        dmain = run_default_main(bin_dir)
        res['default_mhz'] = dmain['mhz']
        res['default_critical_path_ps'] = dmain.get('critical_path_ps')

    graph, id_to_name = build_graph(bin_dir)
    base = run_sta(graph)
    res['default_recomputed_mhz'] = base['mhz']
    if run_main and base['mhz'] != res['default_mhz']:
        raise RuntimeError('recomputed default %s MHz != archipelago.sta.main %s MHz'
                           % (base['mhz'], res['default_mhz']))
    if not run_main:
        res['default_mhz'] = base['mhz']
        res['default_critical_path_ps'] = base.get('critical_path_ps')

    dt = None
    if os.path.isfile(dt_path) and (config_source == 'design_top' or crosscheck):
        dt = DesignTopConfig(dt_path).bind(id_to_name)

    if config_source == 'bitstream':
        pe_cfg = lambda t: bs.pe(t.x, t.y)            # noqa: E731
        mem_cfg = lambda t: bs.mem(t.x, t.y)          # noqa: E731
    else:
        pe_cfg, mem_cfg = dt.pe, dt.mem

    if bs is not None and dt is not None:
        from archipelago.pnr_graph import TileType
        cc = collections.Counter()
        examples = []
        for tile in graph.get_tiles():
            if tile.tile_type == TileType.PE:
                a, b = bs.pe(tile.x, tile.y), dt.pe(tile)
                if b is None:
                    cc['pe_not_in_design_top'] += 1
                elif a['modes'] == b['modes']:
                    cc['pe_modes_match'] += 1
                else:
                    cc['pe_modes_mismatch'] += 1
                    if len(examples) < 5:
                        examples.append({'tile': tile.tile_id, 'bitstream': a['modes'], 'design_top': b['modes']})
            elif tile.tile_type == TileType.MEM:
                a, b = bs.mem(tile.x, tile.y), dt.mem(tile)
                if b is None:
                    cc['mem_not_in_design_top'] += 1
                elif a['chain_en'] == b['chain_en']:
                    cc['mem_chain_match'] += 1
                else:
                    cc['mem_chain_mismatch'] += 1
                    if len(examples) < 10:
                        examples.append({'tile': tile.tile_id, 'bitstream': a, 'design_top': b})
        res['crosscheck_bitstream_vs_design_top'] = dict(cc)
        if examples:
            res['crosscheck_examples'] = examples
        if cc.get('pe_modes_mismatch') or cc.get('mem_chain_mismatch'):
            warnings.append('bitstream and design_top.json disagree; the bitstream was used'
                            if config_source == 'bitstream' else 'bitstream and design_top.json disagree')

    rep = apply_mode_aware_flags(graph, id_to_name, pe_cfg, mem_cfg)
    cycles = recut_cycles(graph)
    try:
        aware = run_sta(graph)
    except Exception:
        if not cycles['combinational_cycles']:
            raise
        aware = {'mhz': 0, 'critical_path_ps': None}   # combinational_cycles > 0: mode_aware_mhz = 0
    res['mode_aware_mhz'] = aware['mhz']
    res['critical_path_ps'] = aware.get('critical_path_ps')
    res['mode_aware_critical_path'] = {k: aware.get(k) for k in ('glbs', 'pes', 'mems', 'rmux')}
    res['mode_aware_critical_tiles'] = aware.get('critical_tiles', [])
    res.update(rep)
    res.update(cycles)
    res['warnings'] = warnings
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bin_dir')
    ap.add_argument('--bitstream', default=None, help='bitstream (default: the only *.bs in BIN_DIR, else '
                                                       'design_meta.json testing.bitstream)')
    ap.add_argument('--config-source', choices=('auto', 'bitstream', 'design_top'), default='auto')
    ap.add_argument('--table', default=None, help='garnet_pe_mul_table.json (default: searched near this file)')
    ap.add_argument('--no-main', action='store_true', help='take default_mhz from the same graph instead of '
                                                          're-running archipelago.sta.main()')
    ap.add_argument('--json', default=None, help='also write the JSON report to this file')
    a = ap.parse_args(argv)
    sys.setrecursionlimit(10 ** 6)
    try:
        res = analyze(a.bin_dir, a.bitstream, a.config_source, a.table, run_main=not a.no_main)
        code = 0
    except Exception as exc:  # analysis failed: exit 2, no frequency fields
        res = collections.OrderedDict([('tool', TOOL), ('bin', os.path.abspath(a.bin_dir)),
                                       ('error', '%s: %s' % (exc.__class__.__name__, exc)),
                                       ('traceback', traceback.format_exc()[-2000:])])
        code = 2
    line = json.dumps(res, default=str)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(res, f, indent=1, default=str)
    sys.stdout.flush()
    print(line)
    return code


if __name__ == '__main__':
    sys.exit(main())
