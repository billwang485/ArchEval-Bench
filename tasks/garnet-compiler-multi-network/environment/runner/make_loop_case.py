#!/usr/bin/env python3
"""Build the 'combinational_loop' case from the conv5_x fixture (Python 3.6+, standard library).

    make_loop_case.py VALID_DIR OUT_DIR

The case adds one loop that contains no register once the configured register modes are applied,
between the MEM ctl$zero_l0 (m28 at (3,12)) and the PE conv$zsel_c07 (p231 at (1,16)) whose bit0 the
MEM's stencil_valid output already drives:

    m28.stencil_valid --(existing 1-bit net e48)--> p231.bit0              register mode DELAY -> BYPASS
    p231.O0 --(new sink on p231's existing output net e522)--> m28.chain_data_in_0
                                              (MEM_input_width_16_num_0)   MEM in UB mode, chain_en = 1

garnet_timing.py treats a BYPASS PE input and the chain inputs (MEM_input_width_16_num_0/1) of a MEM
configured with mode UB and chain_en = 1 as no path break, and does not cut MEM outputs, so it finds
one strongly connected component that still has a cycle (combinational_cycles = 1). For the mapper
the netlist stays acyclic (a cgralib.Mem is a stateful node), so garnet.py --generate-bitstream-only
accepts the files. A loop through PEs only cannot be built: the mapper's netlist loader recurses
through combinational nodes and does not terminate on a PE-only cycle; ponds and registers on a loop
are registered in the analysis.

The pair is chosen so that garnet.py regenerates the same net numbering: the mapper numbers nets in
depth-first visit order, and p231 (output net e522) is visited before any ctl$ MEM sink, so the new
edge does not change the order. (With a PE first reached from the MEM, e.g. conv$mux_l0_g1 next to
ctl$dsel_l0_g1, 78 nets e1884..e1960 are renumbered in the regenerated design.packed.)

Edits (each checked against the source and verified by re-parsing the output):
  design_top.json  one connection added (p231.O0 -> m28.chain_data_in_0); p231's 84-bit instruction
                   constant: bit0 register mode (inst[76:75]) DELAY (3) -> BYPASS (2); m28's
                   metadata and modargs: mode 'lake' -> 'UB', config gains "chain_en": 1 (its
                   stencil_valid entry is kept, so the stencil_valid pin keeps its port remap).
                   The file is re-serialized with json.dumps(indent=1), which reproduces the source
                   byte for byte (checked), so only these values differ.
  design.packed    one sink "(m28, MEM_input_width_16_num_0)" appended to net e522.
  design.route     one segment of 20 nodes appended to net e522 (ROUTE below: east along y = 16 on
                   track 0, then north along x = 3 to (3,12)); every node after the source port is
                   unused by the source design, and the segment is checked hop by hop (SB out ->
                   its RMUX -> the neighbour's SB in -> an SB out allowed by the switch-box table
                   SB_SWITCH, or the destination port). The route was found in canal's dumped
                   routing graph of this interconnect.
  design.place, design_meta.json are copied unchanged.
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
PE_OUT, PE_BIT0 = 'PE_output_width_16_num_0', 'PE_input_width_1_num_0'
MEM_SV, MEM_CHAIN0 = 'MEM_output_width_1_num_2', 'MEM_input_width_16_num_0'
MEM_NAME, PE_NAME = 'ctl$zero_l0', 'conv$zsel_c07'   # m28 at (3,12), p231 at (1,16) in the conv5_x fixture
SIDE_STEP = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}   # canal SB sides: east, south, west, north
ROUTE = [
    'PORT PE_output_width_16_num_0 (1, 16, 16)',
    'SB (0, 1, 16, 0, 1, 16)', 'RMUX 0_0 (1, 16, 16)', 'SB (0, 2, 16, 2, 0, 16)',
    'SB (0, 2, 16, 0, 1, 16)', 'RMUX 0_0 (2, 16, 16)', 'SB (0, 3, 16, 2, 0, 16)',
    'SB (0, 3, 16, 3, 1, 16)', 'RMUX 3_0 (3, 16, 16)', 'SB (0, 3, 15, 1, 0, 16)',
    'SB (0, 3, 15, 3, 1, 16)', 'RMUX 3_0 (3, 15, 16)', 'SB (0, 3, 14, 1, 0, 16)',
    'SB (0, 3, 14, 3, 1, 16)', 'RMUX 3_0 (3, 14, 16)', 'SB (0, 3, 13, 1, 0, 16)',
    'SB (0, 3, 13, 3, 1, 16)', 'RMUX 3_0 (3, 13, 16)', 'SB (0, 3, 12, 1, 0, 16)',
    'PORT MEM_input_width_16_num_0 (3, 12, 16)',
]
# Switch-box internal connections (track_in, side_in, track_out, side_out) of this interconnect, from the
# SWITCH table of canal's dumped routing graph (16.graph; the 1-bit table is identical). It accounts for
# all 1506 internal transitions of the fixture's 16-bit routes.
SB_SWITCH = frozenset([
    (0, 0, 0, 2), (0, 0, 3, 1), (0, 0, 4, 3), (0, 1, 0, 3), (0, 1, 1, 2), (0, 1, 3, 0), (0, 2, 0, 0),
    (0, 2, 0, 3), (0, 2, 4, 1), (0, 3, 0, 1), (0, 3, 0, 2), (0, 3, 1, 0), (1, 0, 0, 3), (1, 0, 1, 2),
    (1, 0, 2, 1), (1, 1, 1, 3), (1, 1, 2, 0), (1, 1, 2, 2), (1, 2, 0, 1), (1, 2, 1, 0), (1, 2, 4, 3),
    (1, 3, 1, 1), (1, 3, 2, 0), (1, 3, 4, 2), (2, 0, 1, 1), (2, 0, 1, 3), (2, 0, 2, 2), (2, 1, 1, 0),
    (2, 1, 2, 3), (2, 1, 3, 2), (2, 2, 1, 1), (2, 2, 2, 0), (2, 2, 3, 3), (2, 3, 2, 1), (2, 3, 3, 0),
    (2, 3, 3, 2), (3, 0, 0, 1), (3, 0, 2, 3), (3, 0, 3, 2), (3, 1, 0, 0), (3, 1, 3, 3), (3, 1, 4, 2),
    (3, 2, 2, 1), (3, 2, 2, 3), (3, 2, 3, 0), (3, 3, 2, 2), (3, 3, 3, 1), (3, 3, 4, 0), (4, 0, 3, 3),
    (4, 0, 4, 1), (4, 0, 4, 2), (4, 1, 0, 2), (4, 1, 4, 0), (4, 1, 4, 3), (4, 2, 1, 3), (4, 2, 3, 1),
    (4, 2, 4, 0), (4, 3, 0, 0), (4, 3, 1, 2), (4, 3, 4, 1)])
SB_RE = re.compile(r'^SB \((\d+), (\d+), (\d+), (\d+), ([01]), 16\)$')
RMUX_RE = re.compile(r'^RMUX (\d)_(\d) \((\d+), (\d+), 16\)$')
ENTRY_RE = re.compile(r'\((\w+), (\w+)\)')


def check_hops(seg, src_port, dst_port):
    """Hop-by-hop shape of a 16-bit route segment from src_port to dst_port."""
    if seg[0] != src_port or seg[-1] != dst_port:
        fail('route does not run from %s to %s' % (src_port, dst_port))
    sx, sy = [int(v) for v in re.findall(r'\d+', src_port)[-3:-1]]
    first = SB_RE.match(seg[1])
    if not first or first.group(5) != '1' or (int(first.group(2)), int(first.group(3))) != (sx, sy):
        fail('route: %s must be an SB output of the source tile' % seg[1])
    i = 1
    while i < len(seg) - 1:
        m = SB_RE.match(seg[i])
        if not m:
            fail('route: expected an SB node at position %d, found %r' % (i, seg[i]))
        t, x, y, s, io = (int(v) for v in m.groups())
        if io == 1:
            r = RMUX_RE.match(seg[i + 1])
            n = SB_RE.match(seg[i + 2]) if i + 2 < len(seg) else None
            dx, dy = SIDE_STEP[s]
            if not r or (int(r.group(1)), int(r.group(2)), int(r.group(3)), int(r.group(4))) != (s, t, x, y) or \
                    not n or tuple(int(v) for v in n.groups()) != (t, x + dx, y + dy, (s + 2) % 4, 0):
                fail('route: %s is not followed by its RMUX and the neighbouring SB input' % seg[i])
            i += 2
        else:
            nxt = seg[i + 1]
            if nxt == dst_port:
                if (x, y) != tuple(int(v) for v in re.findall(r'\d+', dst_port)[-3:-1]):
                    fail('route: the last SB input is not in the destination tile')
                break
            n = SB_RE.match(nxt)
            if not n or n.group(5) != '1' or (int(n.group(2)), int(n.group(3))) != (x, y) or \
                    (t, s, int(n.group(1)), int(n.group(4))) not in SB_SWITCH:
                fail('route: %s -> %s is not a switch-box connection' % (seg[i], nxt))
            i += 1


def fail(msg):
    raise SystemExit('make_loop_case: ' + msg)


def set_field(inst, lo, hi, value):
    mask = ((1 << (hi - lo)) - 1) << lo
    return (inst & ~mask) | ((value << lo) & mask)


# ------------------------------------------------------------------------------------------------
def parse_packed(text):
    """Return (net order, {net: [(blk, port)]}, {net: line index}, id_to_name, lines)."""
    lines = text.split('\n')
    if lines[0].strip() != 'Netlists:':
        fail('design.packed does not start with "Netlists:"')
    nets, where, order, id_to_name = collections.OrderedDict(), {}, [], {}
    section = 'nets'
    for i, line in enumerate(lines[1:], 1):
        s = line.strip()
        if s == 'ID to Names:':
            section = 'ids'
            continue
        if s in ('Netlist Bus:',):
            section = 'bus'
            continue
        if not s:
            continue
        if section == 'nets':
            nid, rest = s.split(': ', 1)
            nets[nid] = ENTRY_RE.findall(rest)
            where[nid] = i
            order.append(nid)
        elif section == 'ids':
            k, v = s.split(': ', 1)
            id_to_name[k] = v
    return order, nets, where, id_to_name, lines


def parse_route(text):
    """Return {net: [[node, ...], ...]} in file order; checks the declared sizes."""
    nets = collections.OrderedDict()
    cur = seg = None
    declared = {}
    for line in text.split('\n'):
        s = line.strip()
        if not s:
            continue
        m = re.match(r'^Net ID: (\S+) Segment Size: (\d+)$', s)
        if m:
            cur = m.group(1)
            if cur in nets:
                fail('design.route: net %s appears twice' % cur)
            nets[cur] = []
            declared[cur] = [int(m.group(2)), []]
            continue
        m = re.match(r'^Segment: (\d+) Size: (\d+)$', s)
        if m:
            if cur is None or int(m.group(1)) != len(nets[cur]):
                fail('design.route: unexpected segment header %r' % s)
            seg = []
            nets[cur].append(seg)
            declared[cur][1].append(int(m.group(2)))
            continue
        if seg is None:
            fail('design.route: node outside a segment: %r' % s)
        seg.append(s)
    for nid, (nseg, sizes) in declared.items():
        if nseg != len(nets[nid]) or sizes != [len(sg) for sg in nets[nid]]:
            fail('design.route: declared sizes of net %s do not match its contents' % nid)
    return nets


def parse_place(text):
    out = {}
    for line in text.split('\n'):
        m = re.match(r'^(\S+)\s+(\d+)\s+(\d+)\s+#(\S+)$', line.strip())
        if m:
            out[m.group(4)] = (int(m.group(2)), int(m.group(3)), m.group(1))
    return out


# ------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('valid_dir')
    ap.add_argument('out_dir')
    a = ap.parse_args(argv)
    src = {n: os.path.join(a.valid_dir, n) for n in ARTIFACTS}
    for n, p in src.items():
        if not os.path.isfile(p):
            fail('missing %s' % p)

    # ---- design_top.json --------------------------------------------------------------------
    with open(src['design_top.json']) as f:
        top_text = f.read()
    top = json.loads(top_text)
    if json.dumps(top, indent=1) != top_text:
        fail('design_top.json is not in json.dumps(indent=1) form; a re-serialization would change more than the edits')
    top_ns, top_mod = top['top'].split('.', 1)
    mod = top['namespaces'][top_ns]['modules'][top_mod]
    insts, conns = mod['instances'], mod['connections']
    peers = collections.defaultdict(list)
    for x, y in conns:
        peers[x].append(y)
        peers[y].append(x)
    pe, mem = PE_NAME, MEM_NAME
    if insts.get(pe, {}).get('modref') != 'global.PE':
        fail('%s is not a global.PE instance' % pe)
    mv = insts.get(mem, {})
    if mv.get('genref') != 'cgralib.Mem':
        fail('%s is not a cgralib.Mem instance' % mem)
    ga = mv.get('genargs', {})
    if ga.get('use_prebuilt_mem', [None, False])[1] is not True or ga.get('num_inputs', [None, 0])[1] < 1:
        fail('%s: the cgralib.Mem type has no chain_data_in_0 port (needs use_prebuilt_mem and num_inputs >= 1)' % mem)
    md = mv.get('metadata') or {}
    if md.get('mode') != 'lake' or 'stencil_valid' not in (md.get('config') or {}) or 'chain_en' in md['config']:
        fail('%s: expected metadata mode "lake" with a stencil_valid config and no chain_en' % mem)
    if mv.get('modargs', {}).get('mode') != ['String', 'lake'] or \
            mv['modargs'].get('config', [None, None])[1] != md['config']:
        fail('%s: modargs mode/config do not mirror the metadata' % mem)
    if peers.get(pe + '.bit0') != [mem + '.stencil_valid']:
        fail('%s.bit0 is not driven by %s.stencil_valid' % (pe, mem))
    if any(k.startswith(mem + '.chain_data_in_0') for k in peers):
        fail('%s.chain_data_in_0 is already connected' % mem)
    if not peers.get(pe + '.O0'):
        fail('%s.O0 drives nothing' % pe)
    consts = [e.split('.')[0] for e in peers.get(pe + '.inst', [])]
    if len(consts) != 1 or insts.get(consts[0], {}).get('genref') != 'coreir.const':
        fail('%s: expected one instruction constant, found %r' % (pe, consts))
    cname = consts[0]
    if len(peers.get(cname + '.out', [])) != 1:
        fail('instruction constant %s is shared' % cname)
    old_s = str(insts[cname]['modargs']['value'][1])
    width, hexpart = old_s.split("'h")
    old_inst = int(hexpart, 16)
    lo, hi = MODE_FIELDS['bit0']
    if (old_inst >> lo) & 3 != DELAY:
        fail('%s: bit0 register mode is %d, expected DELAY (3)' % (pe, (old_inst >> lo) & 3))
    new_inst = set_field(old_inst, lo, hi, BYPASS)
    new_s = "%s'h%0*x" % (width, len(hexpart), new_inst)

    top2 = json.loads(top_text)
    mod2 = top2['namespaces'][top_ns]['modules'][top_mod]
    new_conn = [pe + '.O0', mem + '.chain_data_in_0']
    mod2['connections'].append(new_conn)
    mod2['instances'][cname]['modargs']['value'][1] = new_s
    m2 = mod2['instances'][mem]
    m2['metadata']['mode'] = 'UB'
    m2['metadata']['config']['chain_en'] = 1
    m2['modargs']['mode'] = ['String', 'UB']
    m2['modargs']['config'][1]['chain_en'] = 1
    top_out = json.dumps(top2, indent=1)

    # ---- design.packed ----------------------------------------------------------------------
    with open(src['design.packed']) as f:
        packed_text = f.read()
    order, nets, where, id_to_name, plines = parse_packed(packed_text)
    name_to_id = {v: k for k, v in id_to_name.items()}
    pe_id, mem_id = name_to_id.get(pe), name_to_id.get(mem)
    if not pe_id or not mem_id or pe_id[0] != 'p' or mem_id[0] != 'm':
        fail('ids of %s / %s not found in design.packed' % (pe, mem))
    out_nets = [n for n in order if nets[n][0] == (pe_id, PE_OUT)]
    sv_nets = [n for n in order if nets[n][0] == (mem_id, MEM_SV)]
    if len(out_nets) != 1 or len(sv_nets) != 1:
        fail('expected one net driven by %s.%s and one by %s.%s' % (pe_id, PE_OUT, mem_id, MEM_SV))
    out_net, sv_net = out_nets[0], sv_nets[0]
    if (pe_id, PE_BIT0) not in nets[sv_net][1:]:
        fail('net %s does not reach %s.%s' % (sv_net, pe_id, PE_BIT0))
    if any(e == (mem_id, MEM_CHAIN0) for n in order for e in nets[n]):
        fail('%s.%s already appears in design.packed' % (mem_id, MEM_CHAIN0))
    i = where[out_net]
    plines2 = list(plines)
    plines2[i] = plines[i].rstrip('\n') + '\t(%s, %s)' % (mem_id, MEM_CHAIN0)
    packed_out = '\n'.join(plines2)

    # ---- design.place -----------------------------------------------------------------------
    with open(src['design.place']) as f:
        place = parse_place(f.read())
    if pe_id not in place or mem_id not in place:
        fail('%s / %s not in design.place' % (pe_id, mem_id))
    (px, py, _), (mx, my, _) = place[pe_id], place[mem_id]

    # ---- design.route -----------------------------------------------------------------------
    with open(src['design.route']) as f:
        route_text = f.read()
    rnets = parse_route(route_text)
    if out_net not in rnets or sv_net not in rnets:
        fail('nets %s / %s not in design.route' % (out_net, sv_net))
    src_port = 'PORT %s (%d, %d, 16)' % (PE_OUT, px, py)
    if not any(sg[0] == src_port for sg in rnets[out_net]):
        fail('route of %s does not start at %s' % (out_net, src_port))
    if not any(sg[-1] == 'PORT %s (%d, %d, 1)' % (PE_BIT0, px, py) for sg in rnets[sv_net]):
        fail('route of %s does not reach %s (%d, %d)' % (sv_net, PE_BIT0, px, py))
    used = collections.defaultdict(set)
    for nid, segs in rnets.items():
        for sg in segs:
            for node in sg:
                used[node].add(nid)
    dst_port = 'PORT %s (%d, %d, 16)' % (MEM_CHAIN0, mx, my)
    if dst_port in used:
        fail('%s is already routed' % dst_port)
    seg = list(ROUTE)
    check_hops(seg, src_port, dst_port)
    taken = sorted(set(n for n in seg[1:] if n in used))
    if taken:
        fail('route nodes already used by the source design: %s' % taken[:5])
    track = sorted(set(int(SB_RE.match(n).group(1)) for n in seg if SB_RE.match(n)))
    block_re = re.compile(r'^Net ID: %s Segment Size: (\d+)\n(.*?)(?=\n\n|\n?\Z)' % re.escape(out_net), re.M | re.S)
    mb = block_re.search(route_text)
    if mb is None:
        fail('cannot locate the text block of net %s' % out_net)
    nseg = int(mb.group(1))
    new_block = ('Net ID: %s Segment Size: %d\n%s\nSegment: %d Size: %d\n%s'
                 % (out_net, nseg + 1, mb.group(2), nseg, len(seg), '\n'.join(seg)))
    route_out = route_text[:mb.start()] + new_block + route_text[mb.end():]

    # ---- verification by re-parsing ----------------------------------------------------------
    t2 = json.loads(top_out)
    m2 = t2['namespaces'][top_ns]['modules'][top_mod]
    if m2['connections'][-1] != new_conn or m2['instances'][cname]['modargs']['value'][1] != new_s:
        fail('verification: design_top.json edits missing')
    m2['connections'].pop()
    m2['instances'][cname]['modargs']['value'][1] = old_s
    mm = m2['instances'][mem]
    if (mm['metadata']['mode'], mm['modargs']['mode'], mm['metadata']['config'].pop('chain_en'),
            mm['modargs']['config'][1].pop('chain_en')) != ('UB', ['String', 'UB'], 1, 1):
        fail('verification: MEM edits missing')
    mm['metadata']['mode'] = 'lake'
    mm['modargs']['mode'] = ['String', 'lake']
    if t2 != top:
        fail('verification: design_top.json differs beyond the intended edits')
    pdiff = [k for k, (x, y) in enumerate(zip(plines, packed_out.split('\n'))) if x != y]
    o2, n2, _w, ids2, _l = parse_packed(packed_out)
    if pdiff != [where[out_net]] or o2 != order or ids2 != id_to_name or \
            n2[out_net] != nets[out_net] + [(mem_id, MEM_CHAIN0)] or \
            any(n2[n] != nets[n] for n in order if n != out_net):
        fail('verification: design.packed differs beyond the intended sink')
    r2 = parse_route(route_out)
    if list(r2) != list(rnets) or r2[out_net] != rnets[out_net] + [seg] or \
            any(r2[n] != rnets[n] for n in rnets if n != out_net):
        fail('verification: design.route differs beyond the intended segment')

    os.makedirs(a.out_dir, exist_ok=True)
    for name in ('design.place', 'design_meta.json'):
        shutil.copyfile(src[name], os.path.join(a.out_dir, name))
    for name, text in (('design_top.json', top_out), ('design.packed', packed_out), ('design.route', route_out)):
        with open(os.path.join(a.out_dir, name), 'w') as f:
            f.write(text)
    print(json.dumps({
        'out_dir': os.path.abspath(a.out_dir),
        'loop': ['%s(%s)@(%d,%d).%s' % (mem_id, mem, mx, my, MEM_SV), '%s(%s)@(%d,%d).%s' % (pe_id, pe, px, py, PE_BIT0),
                 '%s.%s' % (pe_id, PE_OUT), '%s.%s' % (mem_id, MEM_CHAIN0)],
        'design_top': {'connections_added': 1, 'instruction_constants_changed': 1, 'constant': cname,
                       'inst_old': old_s, 'inst_new': new_s, 'mem_metadata_changed': mem},
        'design_packed': {'net': out_net, 'sinks_added': 1, 'nets_changed': 1},
        'design_route': {'net': out_net, 'segments_added': 1, 'segment_nodes': len(seg), 'track': track,
                         'segment': seg},
        'loop_input_net': sv_net}))
    return 0


def build(valid_dir, out_dir):
    """make_controls.build-style hook."""
    code = main([valid_dir, out_dir])
    if code:
        raise RuntimeError('combinational_loop case could not be built')


if __name__ == '__main__':
    sys.exit(main())
