"""Reconstruct pinned private corpus bytes at image build using bounded HTTPS."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'build'))
from public_downloads import open_public

FORBIDDEN = {'.git', '.agents', '.codex', '.aws'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def checked(name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or '..' in path.parts
            or '\\' in name or FORBIDDEN.intersection(path.parts)):
        raise ValueError('corpus_archive_path')
    return path


class Bounded:
    def __init__(self, response, limit):
        self.response, self.limit = response, limit
        self.count, self.digest = 0, hashlib.sha256()

    def read(self, size=-1):
        size = 1024**2 if size < 0 else size
        block = self.response.read(min(size, 1024**2, self.limit - self.count + 1))
        self.count += len(block)
        if self.count > self.limit:
            raise ValueError('corpus_download_size')
        self.digest.update(block)
        return block


def acquire(root, lock):
    root, lock = Path(root), Path(lock)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan = json.loads(lock.read_text())
    source, members = plan['source'], plan['members']
    if (plan['schema_version'] != 1 or not 0 < source['bytes'] < 2 * 1024**3
            or not 1 <= len(members) <= 64
            or plan['gzip'] != {'compresslevel': 1, 'mtime': 0, 'filename': ''}):
        raise ValueError('corpus_acquisition_plan')
    wanted, destinations = {}, set()
    for item in members:
        path, destination = checked(item['archive_path']), checked(item['path'])
        if (str(path) in wanted or str(destination) in destinations
                or destination.parts[0] != 'data' or len(destination.parts) != 3
                or not 0 < item['raw_bytes'] <= 256 * 1024**2
                or not 0 < item['compressed_bytes'] <= 64 * 1024**2):
            raise ValueError('corpus_member_plan')
        wanted[str(path)] = item
        destinations.add(str(destination))
    identity = {'lock_sha256': sha(lock), 'driver_sha256': sha(Path(__file__))}
    receipt = root / 'corpus-download.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old.get('identity') != identity or not old.get('complete'):
            raise ValueError('corpus_resume_identity')
        for item in members:
            path = root / item['path']
            if path.is_symlink() or path.stat().st_size != item['compressed_bytes'] or sha(path) != item['compressed_sha256']:
                raise ValueError('corpus_resume_bytes')
        return old
    stage = root / '.corpus-acquire.partial'
    if stage.exists() or (root / 'data').exists():
        raise ValueError('corpus_unfinished_acquisition')
    stage.mkdir(mode=0o700)
    atomic(stage / 'started.json', identity)
    seen, records = set(), []
    expanded, count = 0, 0
    try:
        with open_public(source['url'], timeout=30) as response:
            if response.status != 200 or int(response.headers.get('Content-Length', source['bytes'])) != source['bytes']:
                raise ValueError('corpus_http_status_or_length')
            raw = Bounded(response, source['bytes'])
            with tarfile.open(fileobj=raw, mode='r|gz') as archive:
                for member in archive:
                    count += 1
                    path = str(checked(member.name))
                    expanded += member.size
                    if (count > 20000 or expanded > 8 * 1024**3
                            or not 0 <= member.size <= 256 * 1024**2
                            or not (member.isfile() or member.isdir())):
                        raise ValueError('corpus_archive_bound_or_type')
                    if path not in wanted:
                        continue
                    item = wanted[path]
                    if path in seen or not member.isfile() or member.size != item['raw_bytes']:
                        raise ValueError('corpus_selected_member_identity')
                    seen.add(path)
                    target = stage / item['path']
                    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    digest, observed = hashlib.sha256(), 0
                    with archive.extractfile(member) as inp, target.open('xb') as out:
                        with gzip.GzipFile(filename='', mode='wb', fileobj=out, compresslevel=1, mtime=0) as compressed:
                            for block in iter(lambda: inp.read(1024**2), b''):
                                observed += len(block)
                                if observed > member.size:
                                    raise ValueError('corpus_member_size')
                                digest.update(block)
                                compressed.write(block)
                    if (observed != item['raw_bytes'] or digest.hexdigest() != item['raw_sha256']
                            or target.stat().st_size != item['compressed_bytes']
                            or sha(target) != item['compressed_sha256']):
                        raise ValueError('corpus_member_bytes')
                    records.append(item)
                    atomic(stage / 'progress.json', {'members': records, 'archive_not_yet_verified': True})
            while raw.read(1024**2):
                pass
            if raw.count != source['bytes'] or raw.digest.hexdigest() != source['sha256']:
                raise ValueError('corpus_whole_archive_identity')
            final_url = response.url
        if seen != set(wanted):
            raise ValueError('corpus_missing_members')
        result = {'identity': identity, 'complete': True, 'url': source['url'], 'final_url': final_url,
                  'status': 200, 'bytes': raw.count, 'sha256': raw.digest.hexdigest(),
                  'archive_members': count, 'expanded_bytes_processed': expanded, 'members': records}
        (stage / 'data').replace(root / 'data')
        atomic(receipt, result)
        return result
    except Exception as exc:
        # Network helper errors have sanitized redirect URLs; retain failure and
        # any partial bytes. A fresh image build never promotes partial inputs.
        atomic(stage / 'failure.json', {'type': type(exc).__name__, 'error': str(exc)})
        raise


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=HERE)
    p.add_argument('--lock', type=Path, default=HERE / 'corpus-acquisition.json')
    args = p.parse_args()
    result = acquire(args.root, args.lock)
    print('CORPUS_BUILD_ACQUIRED', len(result['members']), result['sha256'], flush=True)


if __name__ == '__main__':
    main()
