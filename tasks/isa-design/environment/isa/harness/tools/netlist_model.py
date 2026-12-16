#!/usr/bin/env python3
"""The model with the synthesized core complexes in place of their RTL.

What area and timing measure is the netlist the synthesis flow gives; what the tiles measure is Verilator's
reading of the RTL. The two tools give some constructs different meanings (an undefined value, a unique or
priority case no item matches, an index out of range, a division by zero, a net with two drivers, a macro
defined in an earlier source). This model runs the netlist itself: each of the nine core complexes is the mapped
netlist of its class's measured member (ppa.sh core<i>, <part>/netlist.v.gz), the rest of the cluster the RTL. The
verifier compares its cycles and results with the RTL model's.

    netlist_model.py --rtl <build_model.py out dir> --base <base tree> --liberty <standard cells .lib>
                     --netlist <core i>=<netlist.v.gz> [...] --class <i,j,...> [...] --out <dir>
                     [--jobs N] [--threads N] [--user uid:gid] [--timeout s]
        Writes <out>/snitch_cluster_bin.vlt and <out>/netlist_model.json ({"ok": bool, "errors": [...], ...}).

The model's file list stays as it is but for three sources, whose copies are in <out>/src: in place of snitch_cc.sv
a module snitch_cc with the same parameters and ports (and a parameter GlsCore, the core's index) that is the
netlist of the core's class; snitch_cluster.sv passing GlsCore; the testharness, whose probes inside the DMA core
complex (the DMA engine's ports) become its ports or constants, as a netlist has no such hierarchy.
"""
import argparse
import gzip
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_model import BOOTDATA, FESVR, TB_CC, TB_DIR, VLT_CC, VLT_FLAGS  # noqa: E402

CC_SOURCE = 'hw/snitch_cluster/src/snitch_cc.sv'
CLUSTER_SOURCE = 'hw/snitch_cluster/src/snitch_cluster.sv'
TESTHARNESS = 'target/sim/tb/testharness.sv'
CORES = 9
# The testharness's probes inside the DMA core complex, as the ports of snitch_cc or constants.
DMA_ENGINE = '.i_snitch_cc.gen_dma.i_idma_inst64_top.'
DMA_PROBES = (('axi_req_o', '.i_snitch_cc.axi_dma_req_o'), ('axi_res_i', '.i_snitch_cc.axi_dma_res_i'))
DMA_LAUNCH = re.compile(r'i_snitch_cluster\.i_cluster\.gen_core\[MxComputeCores\]\.i_snitch_cc\.gen_dma\.i_idma_inst64_top\.'
                        r'(acc_req_i\.data_op|acc_req_valid_i|acc_req_ready_o)')


def closing(text, start, op='(', cl=')'):
    """Index of the bracket closing the one at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == op:
            depth += 1
        elif text[i] == cl:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError('unbalanced %s' % op)


def no_comments(text):
    return re.sub(r'//[^\n]*|/\*.*?\*/', ' ', text, flags=re.S)


def top_level(text):
    """The comma-separated items of text at bracket depth 0."""
    out, depth, cur = [], 0, []
    for c in text:
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        if c == ',' and depth == 0:
            out.append(''.join(cur))
            cur = []
        else:
            cur.append(c)
    if ''.join(cur).strip():
        out.append(''.join(cur))
    return out


def header(text, name):
    """(position of the module keyword, of the parameters' '#(' or None, of the ports' '(', of the header's end,
    parameter names, port names) of a module's declaration."""
    m = re.search(r'\bmodule\s+%s\b' % re.escape(name), text)
    if not m:
        raise ValueError('no module %s' % name)
    hash_at = None
    i = m.end()
    tail = re.compile(r'\s*(import\s+[\w:*,\s]+;\s*)*')
    i = tail.match(text, i).end()
    if text[i] == '#':
        hash_at = i
        i = closing(text, text.index('(', i)) + 1
        i = re.compile(r'\s*').match(text, i).end()
    if text[i] != '(':
        raise ValueError('module %s: no port list' % name)
    end = closing(text, i)
    params = []
    if hash_at is not None:
        body = no_comments(text[text.index('(', hash_at) + 1:closing(text, text.index('(', hash_at))])
        for item in top_level(body):
            if re.match(r'\s*localparam\b', item):
                continue
            left = item.split('=', 1)[0]
            params.append(re.findall(r'[A-Za-z_]\w*', re.sub(r'\[[^\]]*\]', ' ', left))[-1])
    ports = [re.findall(r'[A-Za-z_]\w*', re.sub(r'\[[^\]]*\]', ' ', item))[-1]
             for item in top_level(no_comments(text[i + 1:end]))]
    return m.start(), hash_at, i, end + 1, params, ports


def sv_expr(function):
    """A liberty boolean function as a SystemVerilog expression."""
    e = re.sub(r"(\w+)'", r'~\1', function)
    return e.replace('!', '~').replace('*', '&').replace('+', '|')


def block(text, start):
    i = text.index('{', start)
    return text[i + 1:closing(text, i, '{', '}')]


def cell_models(lib, used):
    """Function models of the standard cells a netlist uses, from the liberty file."""
    out = []
    for name in sorted(used):
        m = re.search(r'\bcell\s*\(\s*"?%s"?\s*\)' % re.escape(name), lib)
        if not m:
            raise ValueError('cell %s is not in the library' % name)
        c = block(lib, m.end())
        pins = {}
        for p in re.finditer(r'\bpin\s*\(\s*"?(\w+)"?\s*\)', c):
            b = block(c, p.end())
            d = re.search(r'\bdirection\s*:\s*"?(\w+)"?', b)
            f = re.search(r'\bfunction\s*:\s*"([^"]*)"', b)
            pins[p.group(1)] = (d.group(1) if d else None, f.group(1) if f else None)
        inputs = sorted(p for p, v in pins.items() if v[0] == 'input')
        outputs = sorted(p for p, v in pins.items() if v[0] == 'output')
        body = []
        ff = re.search(r'\bff\s*\(\s*"?(\w+)"?\s*,\s*"?(\w+)"?\s*\)', c)
        latch = re.search(r'\blatch\s*\(\s*"?(\w+)"?\s*,\s*"?(\w+)"?\s*\)', c)
        if re.search(r'\bstatetable\s*\(', c):
            if not re.search(r'lgcp_', name):
                raise ValueError('cell %s: a state table this tool does not read' % name)
            en = 'GATE | SCE' if 'SCE' in inputs else 'GATE'
            body += ['  logic q;', '  always_latch if (!CLK) q = %s;' % en, '  assign GCLK = CLK & q;']
        elif ff or latch:
            g = ff or latch
            b = block(c, g.end())
            attr = {k: sv_expr(v) for k, v in re.findall(r'(\w+)\s*:\s*"([^"]*)"', b)}
            q, qn = g.group(1), g.group(2)
            body += ['  logic %s; wire %s = ~%s;' % (q, qn, q)]
            clr, pre = attr.get('clear'), attr.get('preset')
            if clr:
                body.append('  wire clr = %s;' % clr)
            if pre:
                body.append('  wire pre = %s;' % pre)
            steps = (['if (clr) %s <= 1\'b0;' % q] if clr else []) + (['if (pre) %s <= 1\'b1;' % q] if pre else [])
            if ff:
                sens = ['posedge ck'] + (['posedge clr'] if clr else []) + (['posedge pre'] if pre else [])
                steps.append('%s <= %s;' % (q, attr['next_state']))
                body += ['  wire ck = %s;' % attr['clocked_on'],
                         '  always @(%s) %s' % (' or '.join(sens), ' else '.join(steps))]
            else:
                steps.append('if (%s) %s <= %s;' % (attr['enable'], q, attr['data_in']))
                body.append('  always_latch %s' % ' else '.join(steps))
            body += ['  assign %s = %s;' % (p, sv_expr(pins[p][1])) for p in outputs]
        else:
            for p in outputs:
                f = pins[p][1]
                if f is None:
                    raise ValueError('cell %s: output %s has no function' % (name, p))
                body.append("  assign %s = %s;" % (p, {'1': "1'b1", '0': "1'b0"}.get(f.strip(), sv_expr(f))))
        decl = ', '.join(['input logic ' + p for p in inputs] + ['output logic ' + p for p in outputs])
        out.append('module %s (%s);\n%s\nendmodule\n' % (name, decl, '\n'.join(body)))
    return ''.join(out)


CELL = re.compile(r'^\s*(sg13g2_\w+)\s', re.M)
MODULE = re.compile(r'^\s*module\s+(\\\S+|\w+)', re.M)
NET_PORT = re.compile(r'^\s*(input|output)\s+(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?(\\\S+|\w+)\s*;', re.M)


def read_netlist(path, core):
    """(text, cells used, top module, {(port, bit): (direction, netlist port)}, widths seen) of a part's netlist."""
    with gzip.open(path, 'rt', errors='surrogateescape') as f:
        text = f.read()
    tops = [m for m in MODULE.findall(text) if m.lstrip('\\').startswith('snitch_cc$')]
    tops = [m for m in tops if ('gen_core[%d].i_snitch_cc' % core) in m]
    if len(tops) != 1:
        raise ValueError('core %d: %d top modules in its netlist' % (core, len(tops)))
    i = text.index(tops[0] + ' ') if tops[0].startswith('\\') else re.search(r'\bmodule\s+%s\b' % tops[0], text).start()
    j = text.index('endmodule', i)
    ports = {}
    for d, msb, lsb, name in NET_PORT.findall(text[i:j]):
        ports[name] = (d, int(msb) if msb else None, int(lsb) if lsb else None)
    return text, set(CELL.findall(text)), tops[0], ports


def bit_of(netlist_port, rtl_ports):
    """(RTL port, bit) a netlist port is: splitnets -ports -format __v writes a bit of port p as p_<bit>_ (a wider
    index of the same port with no suffix for a one-bit port)."""
    n = netlist_port.lstrip('\\').strip()
    if n in rtl_ports:
        return n, None
    m = re.fullmatch(r'(.*)[_v](\d+)[_v]?', n)
    if m:
        for base in (m.group(1), m.group(1).rstrip('_')):
            if base in rtl_ports:
                return base, int(m.group(2))
    return None, None


def wrapper(source, ports, classes, tops):
    """The module snitch_cc: source is the original's header with GlsCore added."""
    lines = []
    for k, (cores, top, nets) in enumerate(classes):
        cond = ' || '.join('GlsCore == %d' % c for c in cores)
        lines.append('  %sif (%s) begin : gen_netlist%d' % ('else ' if k else '', cond, k))
        conn = []
        for p in sorted({p for p, _ in nets.values()}):
            d = next(tops[top][n][0] for n, (q, _) in nets.items() if q == p)
            lines.append('    logic [$bits(%s)-1:0] p_%s;' % (p, p))
            lines.append('    assign %s;' % ('p_%s = %s' % (p, p) if d == 'input' else '%s = p_%s' % (p, p)))
        for n, (p, b) in sorted(nets.items()):
            conn.append('      .%s (p_%s%s)' % (n + (' ' if n.startswith('\\') else ''), p, '' if b is None else '[%d]' % b))
        esc = top + ' ' if top.startswith('\\') else top
        lines.append('    %s i_netlist (\n%s\n    );' % (esc, ',\n'.join(conn)))
        lines.append('  end')
    return source + '\n' + '\n'.join(lines) + '\nendmodule\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rtl', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--netlist', action='append', required=True, help='<core>=<netlist.v.gz>')
    ap.add_argument('--class', dest='classes', action='append', required=True, help='<core>,<core>,...')
    ap.add_argument('--liberty', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--user')
    ap.add_argument('--timeout', type=int, default=7200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {'ok': False, 'errors': []}

    def finish():
        with open(os.path.join(a.out, 'netlist_model.json'), 'w') as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res))
        sys.exit(0 if res['ok'] else 1)

    base = os.path.realpath(a.base)
    src = os.path.join(a.out, 'src')
    os.makedirs(src, exist_ok=True)
    netlists = dict(x.split('=', 1) for x in a.netlist)
    try:
        flist = open(os.path.join(a.rtl, 'model.f')).read().splitlines()

        def listed(suffix):
            found = [x for x in flist if not x.startswith('+') and os.path.realpath(x).endswith('/' + suffix)]
            if len(found) != 1:
                raise ValueError('the model\'s file list has %d entries for %s' % (len(found), suffix))
            return found[0]

        cc_path, cl_path, tb_path = listed(CC_SOURCE), listed(CLUSTER_SOURCE), listed(TESTHARNESS)
        cc = open(cc_path, errors='surrogateescape').read()
        at, hash_at, port_at, end, params, ports = header(cc, 'snitch_cc')
        if hash_at is None:
            raise ValueError('snitch_cc has no parameters')
        new_head = cc[at:hash_at] + '#(\n  parameter int unsigned GlsCore = 0,\n' + \
            cc[cc.index('(', hash_at) + 1:end] + ';\n'
        used, tops, classes, text, covered = set(), {}, [], [], []
        for spec in a.classes:
            cores = [int(x) for x in spec.split(',')]
            covered += cores
            r = cores[0]
            t, cells, top, nets = read_netlist(netlists[str(r)], r)
            used |= cells
            tops[top] = nets
            text.append(t)
            mapped = {}
            for n, (d, msb, lsb) in nets.items():
                if msb is not None:
                    raise ValueError('core %d: port %s of its netlist has more than one bit' % (r, n))
                p, b = bit_of(n, ports)
                if p is None:
                    raise ValueError('core %d: port %s of its netlist is no port of snitch_cc' % (r, n))
                mapped[n] = (p, b)
            classes.append((cores, top, mapped))
        if sorted(covered) != list(range(CORES)):
            raise ValueError('the classes do not cover the nine core complexes: %s' % sorted(covered))
        with open(os.path.join(src, 'snitch_cc_netlist.sv'), 'w', errors='surrogateescape') as f:
            f.write(wrapper(cc[:at] + new_head, ports, classes, tops))
        cl = open(cl_path, errors='surrogateescape').read()
        loop = re.search(r'for\s*\(\s*genvar\s+(\w+)\s*=[^)]*\)\s*begin\s*:\s*gen_core\b', cl)
        if not loop or len(re.findall(r'\bsnitch_cc\s*#\s*\(', cl)) != 1:
            raise ValueError('%s: not one snitch_cc instance in a gen_core loop' % CLUSTER_SOURCE)
        cl = re.sub(r'\bsnitch_cc\s*#\s*\(', 'snitch_cc #(\n      .GlsCore (%s),' % loop.group(1), cl)
        with open(os.path.join(src, 'snitch_cluster.sv'), 'w', errors='surrogateescape') as f:
            f.write(cl)
        with open(os.path.join(src, 'netlists.v'), 'w', errors='surrogateescape') as f:
            f.write('\n'.join(text))
        with open(os.path.join(src, 'cells.v'), 'w') as f:
            f.write(cell_models(open(a.liberty).read(), used))
        # The file list: the RTL model's, with the copies.
        tb = open(tb_path, errors='surrogateescape').read()
        for port, replacement in DMA_PROBES:
            tb = tb.replace(DMA_ENGINE + port, replacement)
        tb = DMA_LAUNCH.sub(lambda m: "'0" if m.group(1).endswith('data_op') else "1'b0", tb)
        if DMA_ENGINE in tb:
            raise ValueError('the testharness has a probe inside the DMA core complex this tool does not replace')
        with open(os.path.join(src, 'testharness.sv'), 'w', errors='surrogateescape') as f:
            f.write(tb)
        swap = {cc_path: [os.path.join(src, 'snitch_cc_netlist.sv')], cl_path: [os.path.join(src, 'snitch_cluster.sv')],
                tb_path: [os.path.join(src, 'testharness.sv')]}
        out = [y for x in flist for y in swap.get(x, [x])]
        out += [os.path.join(src, 'cells.v'), os.path.join(src, 'netlists.v')]
        flist_path = os.path.join(a.out, 'netlist.f')
        with open(flist_path, 'w') as f:
            f.write('\n'.join(out) + '\n')
    except (OSError, ValueError, KeyError, StopIteration) as e:
        res['errors'].append('%s: %s' % (type(e).__name__, str(e)[:400]))
        finish()
    res['cells'] = sorted(used)
    binary = os.path.join(a.out, 'snitch_cluster_bin.vlt')
    mdir = os.path.join(a.out, 'obj')
    flags = [x for x in VLT_FLAGS]
    i = flags.index('--threads')
    flags[i + 1] = str(a.threads)
    cc_files = [os.path.join(base, TB_DIR, x) for x in TB_CC] + [os.path.join(base, BOOTDATA)] + \
        [os.path.join(base, TB_DIR, x) for x in VLT_CC] + [os.path.join(base, FESVR, 'lib', 'libfesvr.a')]
    cmd = ['verilator', '-f', flist_path] + flags + [
        '--Mdir', mdir, '-CFLAGS', '-std=c++20', '-CFLAGS', '-I' + os.path.join(base, FESVR, 'include'),
        '-CFLAGS', '-I' + os.path.join(base, TB_DIR), '-j', str(a.jobs), '-o', binary, '--cc', '--exe', '--build',
        '--top-module', 'testharness'] + cc_files
    if a.user:
        u, g = a.user.split(':')
        cmd = ['/usr/bin/setpriv', '--reuid=' + u, '--regid=' + g, '--clear-groups', '--'] + cmd
    with open(os.path.join(a.out, 'build.log'), 'wb') as log:
        try:
            p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout, cwd=a.out)
        except subprocess.TimeoutExpired:
            res['errors'].append('the netlist model did not build within %d s' % a.timeout)
            finish()
    if p.returncode or not os.path.isfile(binary):
        res['errors'].append('Verilator failed on the netlist model, see build.log')
        finish()
    subprocess.run(['rm', '-rf', mdir], check=False)
    res['ok'] = True
    res['model'] = binary
    finish()


if __name__ == '__main__':
    main()
