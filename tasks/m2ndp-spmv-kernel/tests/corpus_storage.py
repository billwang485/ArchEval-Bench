"""Lossless private image storage; original gzip bytes are restored before evaluation."""
from pathlib import Path, PurePosixPath
import argparse
import gzip
import hashlib
import json
import lzma
import os

BLOCK = 1024**2
FORBIDDEN = {'.git', '.agents', '.codex', '.aws'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic(path, value):
    temporary = path.with_suffix('.json.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def items(root):
    plan = json.loads((root / 'corpus-acquisition.json').read_text())
    assert plan['schema_version'] == 1
    assert plan['gzip'] == {'compresslevel': 1, 'mtime': 0, 'filename': ''}
    assert 1 <= len(plan['members']) <= 64
    seen = set()
    for item in plan['members']:
        path = PurePosixPath(item['path'])
        if (path.is_absolute() or len(path.parts) != 3 or path.parts[0] != 'data'
                or '..' in path.parts or FORBIDDEN.intersection(path.parts)
                or str(path) in seen or '\\' in str(path)
                or not 0 < item['raw_bytes'] <= 256 * BLOCK
                or not 0 < item['compressed_bytes'] <= 64 * BLOCK):
            raise ValueError('storage_member_plan')
        seen.add(str(path))
        yield item


def transcode(source, target, item, packing):
    digest, count = hashlib.sha256(), 0
    if packing:
        inp = gzip.open(source, 'rb')
        out = lzma.open(target, 'xb', preset=1)
    else:
        inp = lzma.open(source, 'rb')
        stream = target.open('xb')
        out = gzip.GzipFile(filename='', mode='wb', fileobj=stream, compresslevel=1, mtime=0)
    try:
        with inp, out:
            for block in iter(lambda: inp.read(BLOCK), b''):
                count += len(block)
                if count > item['raw_bytes']:
                    raise ValueError('storage_expansion_bound')
                digest.update(block)
                out.write(block)
    finally:
        if not packing:
            stream.close()
    if count != item['raw_bytes'] or digest.hexdigest() != item['raw_sha256']:
        raise ValueError('storage_raw_identity')


def operate(root, packing):
    root = Path(root)
    folder = root / 'corpus-storage'
    folder.mkdir(mode=0o700, exist_ok=True)
    lock_hash = sha(root / 'corpus-acquisition.json')
    module_hash = sha(Path(__file__))
    records = []
    for item in items(root):
        original = root / item['path']
        key = hashlib.sha256(item['path'].encode()).hexdigest()
        packed = folder / (key + '.xz')
        record_path = folder / (key + '.json')
        for path in (original, packed, record_path):
            if path.is_symlink():
                raise ValueError('storage_symlink')
        if packing and not record_path.exists():
            if sha(original) != item['compressed_sha256'] or original.stat().st_size != item['compressed_bytes']:
                raise ValueError('storage_original_identity')
            temporary = packed.with_suffix('.xz.partial')
            transcode(original, temporary, item, True)
            packed_hash = sha(temporary)
            temporary.replace(packed)
            restored = packed.with_suffix('.roundtrip.partial')
            transcode(packed, restored, item, False)
            if sha(restored) != item['compressed_sha256'] or restored.stat().st_size != item['compressed_bytes']:
                raise ValueError('storage_roundtrip_identity')
            restored.unlink()
            record = {'item': item, 'lock_sha256': lock_hash, 'module_sha256': module_hash,
                      'packed_sha256': packed_hash, 'packed_bytes': packed.stat().st_size,
                      'roundtrip_exact': True}
            atomic(record_path, record)
        else:
            record = json.loads(record_path.read_text())
        if (record['item'] != item or record['lock_sha256'] != lock_hash
                or record['module_sha256'] != module_hash or not record['roundtrip_exact']
                or packed.stat().st_size != record['packed_bytes']
                or sha(packed) != record['packed_sha256']):
            raise ValueError('storage_packed_identity')
        if packing:
            if original.exists():
                if sha(original) != item['compressed_sha256']:
                    raise ValueError('storage_original_changed')
                original.unlink()
        elif original.exists():
            if sha(original) != item['compressed_sha256'] or original.stat().st_size != item['compressed_bytes']:
                raise ValueError('storage_restored_changed')
        else:
            original.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary = original.with_suffix('.restore.partial')
            transcode(packed, temporary, item, False)
            if sha(temporary) != item['compressed_sha256'] or temporary.stat().st_size != item['compressed_bytes']:
                raise ValueError('storage_restored_identity')
            temporary.replace(original)
        records.append(record)
        print('CORPUS_STORAGE_CASE', item['path'], 'packed' if packing else 'restored', flush=True)
    summary = {'complete': True, 'mode': 'pack' if packing else 'restore',
               'members': len(records), 'lock_sha256': lock_hash, 'module_sha256': module_hash,
               'original_bytes': sum(x['item']['compressed_bytes'] for x in records),
               'packed_bytes': sum(x['packed_bytes'] for x in records)}
    atomic(folder / ('pack-summary.json' if packing else 'restore-summary.json'), summary)
    return summary


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['pack', 'restore', 'serve'])
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    operate(args.root, args.mode == 'pack')
    if args.mode == 'serve':
        os.execv('/usr/local/bin/python3', ['python3', str(args.root / 'development_driver.py')])


if __name__ == '__main__':
    main()
