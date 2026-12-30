#!/usr/bin/env python3
"""Exact int16 CPU reference for garnet-dnn-unit/1 units, and the tensor file format every unit uses.

Pure standard library (Python 3.6 or later; the verifier image runs python3 3.8 without numpy). Every
result is exact: products and sums are Python integers, wrapped to int16 once per node.

API (stable; API_VERSION = 1)
-----------------------------
Tensors are flat lists of Python ints in [-32768, 32767], in file order: element (a0, a1, ..., an) of a
tensor with dims (d0, d1, ..., dn) is at f = a0 + d0*(a1 + d1*(a2 + ...)), first index fastest. A
tensor entry of a unit has "shape" [L, d0/L, d1, ..., dn]; L = shape[0] is its number of lanes and
dims = [shape[0]*shape[1]] + shape[2:]. Lane l of L carries the words f = l + L*k in order of k.

  load_unit(path) -> unit                 read a garnet-dnn-unit/1 file (a garnet-conv-layer/2 file is
                                          converted to the equivalent one-node unit)
  as_unit(spec) -> unit                   the same for an already parsed dict
  unit_tensors(unit) -> {'inputs': [...], 'outputs': [...]}
                                          per external tensor: name, datafile, lanes, dims, words
  read_tensor(path, words=None) -> list   big-endian 16-bit words as signed int16 (an optional PGM P5
                                          header is skipped, as the verifier's I/O check does)
  write_tensor(path, values)              the inverse (values must already be int16)
  read_inputs(unit, directory) -> dict    {input name: values} from the unit's datafiles in directory
  read_outputs(unit, directory) -> dict   {output name: values}
  write_outputs(unit, outputs, directory)
  evaluate(unit, inputs) -> dict          {output name: values}; inputs = {input name: values}
  evaluate_nodes(unit, inputs) -> dict    {node: {'op', 'dims', 'pre', 'value'}}; 'pre' is the node's
                                          wrapped result before its "post", 'value' after it
  check(unit, input_dir, gold_dir=None) -> dict
                                          evaluate the inputs in input_dir and compare with the output
                                          datafiles in gold_dir (default input_dir)
  lane_words(values, lanes) -> list       per-lane word lists (lane l, word k = values[l + lanes*k])
  from_lane_words(streams) -> list        the inverse
  pad_tensor(values, dims, pad, mode='zero', size=None) -> (values, dims)
                                          spatial padding of a [C, H, W] tensor: 'zero' or 'clamp'
                                          (clamp-to-edge, as the native host code pads); size crops the
                                          padded result to its first size rows/columns (the native
                                          stride-2 input is in_img + 2*pad - (stride - 1) wide)
  wrap16(t) -> int                        ((t + 2^15) mod 2^16) - 2^15

Op semantics (garnet-dnn-unit/1 graph; every node result is wrap16 of an exact integer, then "post")
---------------------------------------------------------------------------------------------------
- conv: inputs [X, W]; X dims [n_ic, H, W] with H = W = in_size; W dims [n_oc, n_ic/groups, K, K].
  The node first pads X by "pad" (pad_mode "zero"; "clamp" is accepted for host-side emulation), then
    Y[o][x][y] = wrap16(sum over c < n_ic/groups, i < K, j < K of
                        W[o][c][i][j] * Xp[(o div (n_oc/groups))*(n_ic/groups) + c][S*x + i][S*y + j])
  for x, y < out_size (valid window over the padded input). groups = 1 is dense, groups = n_ic = n_oc
  is depthwise.
- matmul: inputs [X, W]; X dims [K, M], W dims [N, K]: Y[n][m] = wrap16(sum over k of W[n][k] * X[k][m]).
- add: inputs [A, B] of equal dims: Y = wrap16(A + B).
- maxpool: input [X]; Y[c][x][y] = max over i, j < K of Xp[c][S*x + i][S*y + j] (valid window);
  "signed": true compares int16 values (the task's definition); false compares the 16-bit words as
  unsigned (the native maxpooling app's comparison; used only to validate against it).
- post: "relu" is smax(t, 0) on the int16 result; "none" (or absent) leaves it.
- An input reference is a tensor or node name, or {"tensor": name, "stack": s} (the slice s of the
  last, slowest index of a stacked tensor), or {"tensor": name, "crop": [u0, v0], "size": n} (the
  window X[c][u0 + u][v0 + v], u, v < n). Spatial sizes may be an integer or [rows, columns].

Command line: dnn_reference.py check UNIT_JSON DIR [DIR ...]   (each DIR holds inputs and expected outputs)
              dnn_reference.py eval UNIT_JSON IN_DIR OUT_DIR    (writes the outputs' datafiles)
"""
import json
import os
import struct
import sys

API_VERSION = 1
SCHEMA = 'garnet-dnn-unit/1'
LAYER_SCHEMA = 'garnet-conv-layer/2'
INT16_MIN, INT16_MAX = -0x8000, 0x7FFF


def wrap16(t):
    """((t + 2^15) mod 2^16) - 2^15."""
    return ((t + 0x8000) & 0xFFFF) - 0x8000


def _prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def _pair(v, what):
    if isinstance(v, int) and not isinstance(v, bool):
        return v, v
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(t, int) for t in v):
        return int(v[0]), int(v[1])
    raise ValueError('%s must be an integer or [rows, columns], got %r' % (what, v))


# ----------------------------------------------------------------------------------------------
# Unit descriptions
# ----------------------------------------------------------------------------------------------

def tensor_dims(entry):
    """Logical dims of a unit tensor entry from its lane-split shape [L, d0/L, d1, ...]."""
    shape = [int(s) for s in entry['shape']]
    if len(shape) < 2 or any(s <= 0 for s in shape):
        raise ValueError('tensor %s: shape must be [lanes, d0/lanes, ...] with positive entries, got %r'
                         % (entry.get('name'), shape))
    return [shape[0] * shape[1]] + shape[2:]


def unit_tensors(unit):
    """{'inputs': [...], 'outputs': [...]}; each item: name, datafile, lanes, dims, words, shape."""
    unit = as_unit(unit)
    out = {}
    for kind in ('inputs', 'outputs'):
        out[kind] = []
        for t in unit['tensors'][kind]:
            dims = tensor_dims(t)
            out[kind].append({'name': t['name'], 'datafile': t['datafile'], 'lanes': int(t['shape'][0]),
                              'dims': dims, 'words': _prod(dims), 'shape': list(t['shape'])})
    return out


def as_unit(spec):
    """A garnet-dnn-unit/1 dict; a garnet-conv-layer/2 dict is converted to its one-node unit."""
    schema = spec.get('schema')
    if schema == SCHEMA:
        return spec
    if schema != LAYER_SCHEMA:
        raise ValueError('unsupported schema %r (expected %s or %s)' % (schema, SCHEMA, LAYER_SCHEMA))
    p = spec['parameters']
    ins = spec['tensors']['inputs']
    if len(ins) != 2 or len(spec['tensors']['outputs']) != 1:
        raise ValueError('%s: expected inputs [input, kernel] and one output' % LAYER_SCHEMA)
    in_size = tensor_dims(ins[0])[1]
    out_size = (p['in_img'] + 2 * p['pad'] - p['ksize']) // p['stride'] + 1
    node = {'node': spec['tensors']['outputs'][0]['name'], 'op': 'conv',
            'inputs': [ins[0]['name'], ins[1]['name']], 'ksize': p['ksize'], 'stride': p['stride'],
            'n_ic': p['n_ic'], 'n_oc': p['n_oc'], 'groups': 1, 'in_size': in_size, 'pad': 0,
            'out_size': out_size, 'post': 'none'}
    unit = {'schema': SCHEMA, 'parameters': dict(p), 'graph': [node], 'tensors': spec['tensors']}
    if 'limits' in spec:
        unit['limits'] = spec['limits']
    return unit


def load_unit(path):
    with open(path) as f:
        return as_unit(json.load(f))


# ----------------------------------------------------------------------------------------------
# Tensor files and lanes
# ----------------------------------------------------------------------------------------------

def read_tensor(path, words=None):
    """Signed int16 values of a big-endian 16-bit data file (an optional PGM P5 header is skipped)."""
    with open(path, 'rb') as f:
        data = f.read()
    if data[:2] == b'P5':
        pos = 0
        for _ in range(3):
            pos = data.index(b'\n', pos) + 1
        data = data[pos:]
    if len(data) % 2:
        raise ValueError('%s: odd number of bytes' % path)
    n = len(data) // 2
    if words is not None and n != words:
        raise ValueError('%s: %d words, expected %d' % (path, n, words))
    return list(struct.unpack('>%dh' % n, data))


def write_tensor(path, values):
    """Write int16 values as big-endian 16-bit words."""
    for v in values:
        if not INT16_MIN <= v <= INT16_MAX:
            raise ValueError('%s: value %r outside int16' % (path, v))
    with open(path, 'wb') as f:
        f.write(struct.pack('>%dh' % len(values), *values))


def read_inputs(unit, directory):
    return {t['name']: read_tensor(os.path.join(directory, t['datafile']), t['words'])
            for t in unit_tensors(unit)['inputs']}


def read_outputs(unit, directory):
    return {t['name']: read_tensor(os.path.join(directory, t['datafile']), t['words'])
            for t in unit_tensors(unit)['outputs']}


def write_outputs(unit, outputs, directory):
    os.makedirs(directory, exist_ok=True)
    for t in unit_tensors(unit)['outputs']:
        write_tensor(os.path.join(directory, t['datafile']), outputs[t['name']])


def lane_words(values, lanes):
    """Per-lane word lists: lane l, word k = values[l + lanes*k]."""
    if len(values) % lanes:
        raise ValueError('%d words do not divide into %d lanes' % (len(values), lanes))
    return [list(values[l::lanes]) for l in range(lanes)]


def from_lane_words(streams):
    lanes = len(streams)
    n = len(streams[0]) if streams else 0
    if any(len(s) != n for s in streams):
        raise ValueError('lanes of unequal length')
    out = [0] * (lanes * n)
    for l, s in enumerate(streams):
        out[l::lanes] = list(s)
    return out


# ----------------------------------------------------------------------------------------------
# Spatial helpers on [C, H, W] tensors (flat index c + C*(u + H*v))
# ----------------------------------------------------------------------------------------------

def _planes(values, dims):
    """Per-channel planes, index u + H*v."""
    C = dims[0]
    return [values[c::C] for c in range(C)]


def _from_planes(planes, C):
    n = len(planes[0])
    out = [0] * (C * n)
    for c in range(C):
        out[c::C] = planes[c]
    return out


def _pad_plane(plane, H, W, p, mode, size):
    """Pad a plane by p on each side ('zero' or 'clamp'); keep the first size = (rows, cols) of the result."""
    Hp, Wp = size if size is not None else (H + 2 * p, W + 2 * p)
    if mode == 'zero':
        out = [0] * (Hp * Wp)
        for v in range(Wp):
            sv = v - p
            if 0 <= sv < W:
                lo, hi = max(0, p), min(Hp, p + H)       # padded rows with a source row
                if lo < hi:
                    out[v * Hp + lo: v * Hp + hi] = plane[sv * H + lo - p: sv * H + hi - p]
        return out
    if mode == 'clamp':
        us = [min(max(u - p, 0), H - 1) for u in range(Hp)]
        out = []
        for v in range(Wp):
            base = min(max(v - p, 0), W - 1) * H
            out.extend(plane[base + su] for su in us)
        return out
    raise ValueError('pad mode must be zero or clamp, got %r' % mode)


def pad_tensor(values, dims, pad, mode='zero', size=None):
    """Pad a [C, H, W] tensor spatially; returns (values, dims)."""
    C, H, W = dims
    if pad == 0 and size is None:
        return list(values), list(dims)
    sz = _pair(size, 'size') if size is not None else (H + 2 * pad, W + 2 * pad)
    planes = [_pad_plane(pl, H, W, pad, mode, sz) for pl in _planes(values, dims)]
    return _from_planes(planes, C), [C, sz[0], sz[1]]


def _windows(plane, Hp, K, S, Oh, Ow, i, j):
    """[plane[(S*x + i) + Hp*(S*y + j)] for y < Ow for x < Oh] (index x + Oh*y)."""
    out = []
    span = S * (Oh - 1) + 1
    for y in range(Ow):
        base = Hp * (S * y + j) + i
        out.extend(plane[base: base + span: S])
    return out


# ----------------------------------------------------------------------------------------------
# Ops
# ----------------------------------------------------------------------------------------------

def _need(cond, msg):
    if not cond:
        raise ValueError(msg)


def _conv(node, args):
    name = node.get('node')
    _need(len(args) == 2, 'node %s: conv takes [input, weights]' % name)
    (xd, xv), (wd, wv) = args
    K, S = int(node['ksize']), int(node['stride'])
    n_ic, n_oc = int(node['n_ic']), int(node['n_oc'])
    g = int(node.get('groups', 1))
    _need(g >= 1 and n_ic % g == 0 and n_oc % g == 0, 'node %s: groups must divide n_ic and n_oc' % name)
    icg, ocg = n_ic // g, n_oc // g
    _need(len(xd) == 3 and xd[0] == n_ic, 'node %s: input dims %r, expected [%d, H, W]' % (name, xd, n_ic))
    H, W = xd[1], xd[2]
    if 'in_size' in node:
        _need((H, W) == _pair(node['in_size'], 'in_size'),
              'node %s: input is %dx%d, in_size is %r' % (name, H, W, node['in_size']))
    _need(wd == [n_oc, icg, K, K], 'node %s: weight dims %r, expected %r' % (name, wd, [n_oc, icg, K, K]))
    p = int(node.get('pad', 0))
    mode = node.get('pad_mode', 'zero')
    Hp, Wp = H + 2 * p, W + 2 * p
    Oh, Ow = (Hp - K) // S + 1, (Wp - K) // S + 1
    if 'out_size' in node:
        _need((Oh, Ow) == _pair(node['out_size'], 'out_size'),
              'node %s: output is %dx%d, out_size is %r' % (name, Oh, Ow, node['out_size']))
    _need(Oh >= 1 and Ow >= 1, 'node %s: empty output' % name)
    planes = _planes(xv, xd)
    if p:
        planes = [_pad_plane(pl, H, W, p, mode, (Hp, Wp)) for pl in planes]
    n_out = Oh * Ow
    win = {}
    out_planes = []
    for o in range(n_oc):
        c0 = (o // ocg) * icg
        acc = [0] * n_out
        for cl in range(icg):
            c = c0 + cl
            for j in range(K):
                for i in range(K):
                    w = wv[o + n_oc * (cl + icg * (i + K * j))]
                    if not w:
                        continue
                    key = (c, i, j)
                    patch = win.get(key)
                    if patch is None:
                        patch = win[key] = _windows(planes[c], Hp, K, S, Oh, Ow, i, j)
                    acc = [a + w * b for a, b in zip(acc, patch)]
        out_planes.append([((a + 0x8000) & 0xFFFF) - 0x8000 for a in acc])
    return [n_oc, Oh, Ow], _from_planes(out_planes, n_oc)


def _matmul(node, args):
    name = node.get('node')
    _need(len(args) == 2, 'node %s: matmul takes [X, W]' % name)
    (xd, xv), (wd, wv) = args
    K, M, N = int(node['K']), int(node['M']), int(node['N'])
    _need(xd == [K, M], 'node %s: X dims %r, expected [%d, %d]' % (name, xd, K, M))
    _need(wd == [N, K], 'node %s: W dims %r, expected [%d, %d]' % (name, wd, N, K))
    out = [0] * (N * M)
    for m in range(M):
        xcol = xv[K * m: K * (m + 1)]
        for n in range(N):
            wrow = wv[n::N]
            out[n + N * m] = wrap16(sum(a * b for a, b in zip(wrow, xcol)))
    return [N, M], out


def _add(node, args):
    name = node.get('node')
    _need(len(args) == 2, 'node %s: add takes [A, B]' % name)
    (ad, av), (bd, bv) = args
    _need(ad == bd, 'node %s: operand dims differ: %r and %r' % (name, ad, bd))
    if 'channels' in node:
        _need(ad[0] == int(node['channels']), 'node %s: %d channels, expected %s' % (name, ad[0], node['channels']))
    if 'size' in node and len(ad) == 3:
        _need((ad[1], ad[2]) == _pair(node['size'], 'size'), 'node %s: operands are %dx%d, size is %r'
              % (name, ad[1], ad[2], node['size']))
    return list(ad), [((a + b + 0x8000) & 0xFFFF) - 0x8000 for a, b in zip(av, bv)]


def _maxpool(node, args):
    name = node.get('node')
    _need(len(args) == 1, 'node %s: maxpool takes [input]' % name)
    (xd, xv), = args
    K, S = int(node['ksize']), int(node['stride'])
    _need(len(xd) == 3, 'node %s: input dims %r, expected [C, H, W]' % (name, xd))
    C, H, W = xd
    if 'channels' in node:
        _need(C == int(node['channels']), 'node %s: %d channels, expected %s' % (name, C, node['channels']))
    if 'in_size' in node:
        _need((H, W) == _pair(node['in_size'], 'in_size'), 'node %s: input is %dx%d, in_size is %r'
              % (name, H, W, node['in_size']))
    p = int(node.get('pad', 0))
    planes = _planes(xv, xd)
    if p:
        planes = [_pad_plane(pl, H, W, p, node.get('pad_mode', 'clamp'), (H + 2 * p, W + 2 * p)) for pl in planes]
    Hp, Wp = H + 2 * p, W + 2 * p
    Oh, Ow = (Hp - K) // S + 1, (Wp - K) // S + 1
    if 'out_size' in node:
        _need((Oh, Ow) == _pair(node['out_size'], 'out_size'), 'node %s: output is %dx%d, out_size is %r'
              % (name, Oh, Ow, node['out_size']))
    signed = bool(node.get('signed', True))
    out_planes = []
    for pl in planes:
        src = pl if signed else [t & 0xFFFF for t in pl]
        best = None
        for j in range(K):
            for i in range(K):
                win = _windows(src, Hp, K, S, Oh, Ow, i, j)
                best = win if best is None else [a if a >= b else b for a, b in zip(best, win)]
        out_planes.append(best if signed else [wrap16(t) for t in best])
    return [C, Oh, Ow], _from_planes(out_planes, C)


OPS = {'conv': _conv, 'matmul': _matmul, 'add': _add, 'maxpool': _maxpool}


def _post(values, post):
    if post in (None, 'none'):
        return values
    if post == 'relu':
        return [t if t > 0 else 0 for t in values]
    raise ValueError('unknown post %r' % post)


def _resolve(env, ref, node_name):
    if isinstance(ref, str):
        _need(ref in env, 'node %s: unknown input %r' % (node_name, ref))
        return env[ref]
    _need(isinstance(ref, dict) and 'tensor' in ref, 'node %s: bad input reference %r' % (node_name, ref))
    _need(set(ref) <= {'tensor', 'stack', 'crop', 'size'}, 'node %s: unknown keys in %r' % (node_name, ref))
    dims, vals = _resolve(env, ref['tensor'], node_name)
    if 'stack' in ref:
        s = int(ref['stack'])
        _need(len(dims) >= 2 and 0 <= s < dims[-1], 'node %s: stack %d of dims %r' % (node_name, s, dims))
        block = _prod(dims[:-1])
        dims, vals = dims[:-1], vals[s * block:(s + 1) * block]
    if 'crop' in ref:
        _need(len(dims) == 3, 'node %s: crop needs a [C, H, W] tensor, got %r' % (node_name, dims))
        u0, v0 = _pair(ref['crop'], 'crop')
        h, w = _pair(ref['size'], 'size')
        C, H, W = dims
        _need(u0 >= 0 and v0 >= 0 and u0 + h <= H and v0 + w <= W,
              'node %s: crop %r size %r outside %dx%d' % (node_name, ref['crop'], ref['size'], H, W))
        out = []
        for v in range(w):
            for u in range(h):
                base = C * ((u0 + u) + H * (v0 + v))
                out.extend(vals[base: base + C])
        dims, vals = [C, h, w], out
    return list(dims), vals


def _check_values(name, values, words):
    _need(len(values) == words, 'tensor %s: %d values, expected %d' % (name, len(values), words))
    for v in values:
        if not (isinstance(v, int) and INT16_MIN <= v <= INT16_MAX):
            raise ValueError('tensor %s: value %r is not an int16' % (name, v))


def evaluate_nodes(unit, inputs):
    """Evaluate every node: {node: {'op', 'dims', 'pre', 'value'}} in graph order."""
    unit = as_unit(unit)
    specs = unit_tensors(unit)
    env = {}
    for t in specs['inputs']:
        _need(t['name'] in inputs, 'missing input tensor %s' % t['name'])
        vals = list(inputs[t['name']])
        _check_values(t['name'], vals, t['words'])
        env[t['name']] = (t['dims'], vals)
    nodes = {}
    for node in unit['graph']:
        name = node['node']
        _need(name not in env, 'node %s: name already defined' % name)
        op = node['op']
        _need(op in OPS, 'node %s: unknown op %r' % (name, op))
        args = [_resolve(env, ref, name) for ref in node['inputs']]
        dims, pre = OPS[op](node, args)
        value = _post(pre, node.get('post', 'none'))
        env[name] = (dims, value)
        nodes[name] = {'op': op, 'dims': dims, 'pre': pre, 'value': value}
    for t in specs['outputs']:
        _need(t['name'] in nodes, 'output %s is not a graph node' % t['name'])
        _need(nodes[t['name']]['dims'] == t['dims'], 'output %s: graph gives dims %r, tensor has %r'
              % (t['name'], nodes[t['name']]['dims'], t['dims']))
    return nodes


def evaluate(unit, inputs):
    """{output name: int16 values} of the unit on inputs {input name: int16 values}."""
    unit = as_unit(unit)
    nodes = evaluate_nodes(unit, inputs)
    return {t['name']: nodes[t['name']]['value'] for t in unit_tensors(unit)['outputs']}


def compare(expected, actual, limit=5):
    """Mismatch count and the first few mismatching flat indices of two value lists."""
    if len(expected) != len(actual):
        return {'equal': False, 'mismatches': None, 'reason': 'lengths %d and %d' % (len(expected), len(actual))}
    bad = [k for k, (a, b) in enumerate(zip(expected, actual)) if a != b]
    return {'equal': not bad, 'mismatches': len(bad), 'words': len(expected),
            'first': [(k, expected[k], actual[k]) for k in bad[:limit]]}


def check(unit, input_dir, gold_dir=None):
    """Evaluate the inputs in input_dir; compare with the output datafiles in gold_dir (default input_dir)."""
    unit = as_unit(unit)
    outs = evaluate(unit, read_inputs(unit, input_dir))
    golds = read_outputs(unit, gold_dir or input_dir)
    per = {name: compare(golds[name], outs[name]) for name in outs}
    return {'equal': all(r['equal'] for r in per.values()), 'outputs': per}


def main(argv):
    if len(argv) >= 3 and argv[0] == 'check':
        unit = load_unit(argv[1])
        ok = True
        for d in argv[2:]:
            r = check(unit, d)
            ok = ok and r['equal']
            print(json.dumps({'dir': d, 'equal': r['equal'],
                              'mismatches': {k: v['mismatches'] for k, v in r['outputs'].items()}}))
        return 0 if ok else 1
    if len(argv) == 4 and argv[0] == 'eval':
        unit = load_unit(argv[1])
        write_outputs(unit, evaluate(unit, read_inputs(unit, argv[2])), argv[3])
        return 0
    sys.stderr.write(__doc__.split('Command line:')[1])
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
