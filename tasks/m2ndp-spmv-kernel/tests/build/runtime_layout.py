"""Remove build-only installations after retaining exact runtime identities."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def installed():
    result = subprocess.run(['dpkg-query', '-W', '-f=${db:Status-Status} ${binary:Package}\n'],
                            check=True, capture_output=True, text=True)
    return sorted(line.split()[1] for line in result.stdout.splitlines()
                  if line.startswith('installed '))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['capture', 'prune'], default='prune')
    p.add_argument('--base-state', required=True, type=Path)
    p.add_argument('--simulator', type=Path)
    p.add_argument('--packages', type=Path)
    args = p.parse_args()
    if args.mode == 'capture':
        args.base_state.write_text(json.dumps({'installed': installed()}, indent=2) + '\n')
        return
    if args.simulator is None or args.packages is None:
        p.error('prune requires --simulator and --packages')
    root = args.simulator
    # Retain every pre-existing Python-base package, including Python runtime
    # libraries that are also members of the pinned compiler build closure.
    baseline = set(json.loads(args.base_state.read_text())['installed'])
    packages = [x['package'] for x in json.loads(args.packages.read_text())['packages']
                if x['package'] != 'time' and x['package'] not in baseline
                and x['package'] + ':amd64' not in baseline]
    paths = [root / 'functional-build/bin/FuncSim', root / 'timing-build/bin/NDPSim']
    paths += sorted(root.glob('*-build/lib/*.so'))
    before = {str(x.relative_to(root)): sha(x) for x in paths}
    linked = {}
    for path in paths[:2]:
        result = subprocess.run(['ldd', str(path)], check=True, capture_output=True, text=True)
        for line in result.stdout.splitlines():
            fields = line.split()
            if '=>' in fields and len(fields) > 2 and fields[2].startswith('/'):
                target = Path(fields[2]).resolve()
                linked[str(target)] = sha(target)
            elif fields and fields[0].startswith('/'):
                target = Path(fields[0]).resolve()
                linked[str(target)] = sha(target)
    dependencies = root / 'dependencies'
    shutil.rmtree(dependencies)
    with (root / 'runtime-package-removal.log').open('w') as log:
        subprocess.run(['dpkg', '--purge', *packages], check=True, stdout=log,
                       stderr=subprocess.STDOUT, timeout=120)
    assert {str(x.relative_to(root)): sha(x) for x in paths} == before
    assert {name: sha(Path(name)) for name in linked} == linked
    assert baseline <= set(installed())
    for path in paths[:2]:
        subprocess.run(['ldd', str(path)], check=True, stdout=subprocess.DEVNULL)
    receipt = {'schema_version': 1, 'removed_build_packages': packages,
               'retained_base_packages': sorted(baseline),
               'removed_dependency_materialization': str(dependencies),
               'retained_executables_and_libraries': before, 'runtime_libraries': linked,
               'runtime_identity_unchanged': True,
               'source_and_notices_retained': True}
    (root / 'runtime-layout.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
