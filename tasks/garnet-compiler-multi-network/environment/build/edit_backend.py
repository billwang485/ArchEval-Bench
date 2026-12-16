#!/usr/bin/env python3
"""Remove the native ResNet design's placement and pipelining code paths from the backend (plan of
2026-10-20): garnet/mapper/netlist_graph.py, garnet/mapper/netlist_util.py and
archipelago/archipelago/pipeline.py. Line edits on the pinned image's files (1-based line numbers of
the original file): delete ranges, replace one line, dedent a range. The sha256 of every file is
checked before and after the edit; the build stops on any difference.

  edit_backend.py AHA_ROOT
"""
import hashlib
import os
import sys

EDITS = {
    'garnet/mapper/netlist_graph.py': {
        'before': '5e4e1607bf34d76d2ed15e94796855af4d7eebf6f739fd4aa9104818247f5d41',
        'after': '094358d2ee000863945b773d5d37910fc43e7e40f51921b8be3ed81710c8a064',
        # get_in_ub_latency; count_input_latencies and get_compute_kernel_latency; remove_mem_reg_tree,
        # _remove_reg_node, _find_source_mem and manualy_place_resnet
        'ops': [('delete', 97, 111), ('delete', 122, 217), ('delete', 251, 483)],
    },
    'garnet/mapper/netlist_util.py': {
        'before': 'e3a6905b900b9da936e80d7ce7b88eae74f1851afb88a2b9fb7482565597c3c6',
        'after': '8819075a5c22861962109b452ad759f5086f4dd5af5cfa9143597d9675bbf563',
        # create_register_chain_IO2MEM and create_register_chain_MEM2PE; the IO2MEM_REG_CHAIN branch of
        # visit_Select (the register tree is used for every input broadcast); the two disabled MEM-to-PE
        # branches; the MANUAL_PLACER branch of create_netlist_info (GLB_LEVEL_PE stays)
        'ops': [('delete', 645, 831), ('delete', 845, 845), ('dedent', 846, 853, 4), ('delete', 854, 861),
                ('delete', 863, 889), ('delete', 1257, 1257),
                ('replace', 1258, '    if "GLB_LEVEL_PE" in os.environ:'), ('delete', 1261, 1270)],
    },
    'archipelago/archipelago/pipeline.py': {
        'before': '33a08958280b2680e90eb7d3b55e3a413d4e40ef85aa985fa04e52a09f319044',
        'after': '724cf752429ec2fd9474eecbf6d63dc5a343740df314cbf9c5ac0015f980bcc9',
        # the per-port latency overrides from updated_kernel_latencies.json for the native compute
        # kernels and from ub_latency.json (the GLB-level-PE override stays)
        'ops': [('delete', 802, 802), ('delete', 806, 809), ('delete', 812, 822)],
    },
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def apply(text, ops):
    lines = text.split('\n')
    assert lines[-1] == '', 'file must end with a newline'
    lines = lines[:-1]
    action = {}
    for op in ops:
        kind, a = op[0], op[1]
        b = op[2] if kind in ('delete', 'dedent') else a
        for n in range(a, b + 1):
            assert 1 <= n <= len(lines) and n not in action, (op, n)
            action[n] = op
    out = []
    for n, line in enumerate(lines, 1):
        op = action.get(n)
        if op is None:
            out.append(line)
        elif op[0] == 'replace':
            out.append(op[2])
        elif op[0] == 'dedent':
            assert line[:op[3]] == ' ' * op[3], (op, n)
            out.append(line[op[3]:])
    return '\n'.join(out) + '\n'


def main():
    root = sys.argv[1]
    for rel, e in EDITS.items():
        path = os.path.join(root, rel)
        with open(path, 'rb') as f:
            data = f.read()
        if sha256(data) != e['before']:
            raise SystemExit('%s: sha256 %s, expected %s' % (rel, sha256(data), e['before']))
        new = apply(data.decode(), e['ops']).encode()
        compile(new, path, 'exec')
        if e['after'] and sha256(new) != e['after']:
            raise SystemExit('%s: edited sha256 %s, expected %s' % (rel, sha256(new), e['after']))
        st = os.stat(path)
        with open(path, 'wb') as f:
            f.write(new)
        os.chmod(path, st.st_mode)
        cache = os.path.join(os.path.dirname(path), '__pycache__')
        stem = os.path.splitext(os.path.basename(path))[0] + '.'
        for name in os.listdir(cache) if os.path.isdir(cache) else []:
            if name.startswith(stem) and name.endswith('.pyc'):
                os.remove(os.path.join(cache, name))
        print('%s %s -> %s' % (rel, e['before'], sha256(new)))


if __name__ == '__main__':
    main()
