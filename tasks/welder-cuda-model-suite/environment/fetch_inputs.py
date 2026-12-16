"""Restore the development inputs at image build time, checking every frozen digest."""
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

BLOCK = 4 << 20
PART = 1 << 30
RELEASE = 'https://github.com/billwang485/ArchEval-Bench/releases/download/cuda-dev-v1'


def gzip_header(block):
    if block[:3] != b'\x1f\x8b\x08':
        raise ValueError('Unexpected gzip signature')
    flags = block[3]
    end = 10
    if flags & 4:
        end += 2 + int.from_bytes(block[10:12], 'little')
    for flag in (8, 16):
        if flags & flag:
            end = block.index(b'\0', end) + 1
    if flags & 2:
        end += 2
    return block[:3] + bytes(5) + block[8:10] + block[end:]


def download(url, path, size, normalize=False):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=180) as src, path.open('wb') as out:
                first = True
                while True:
                    block = src.read(BLOCK)
                    if not block:
                        break
                    if first and normalize:
                        block = gzip_header(block)
                    first = False
                    if out.tell() + len(block) > size:
                        raise ValueError('Input exceeds frozen length')
                    out.write(block)
                if out.tell() != size:
                    raise OSError('Incomplete development input')
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def parts(rows, temp, base):
    total = sum(r['size'] for r in rows)
    for i, offset in enumerate(range(0, total, PART)):
        name = 'cuda-dev-%03d.bin' % i
        print('Reading', name, flush=True)
        download(base + '/' + name, temp, min(PART, total - offset))
        with temp.open('rb') as f:
            yield f
        temp.unlink()


def restore(rows, root, base=RELEASE):
    root.mkdir(parents=True, exist_ok=True)
    stream = parts(rows, root / '.part', base)
    current = None
    for r in rows:
        rel = Path(r['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(rel)
        if 'url' in r:
            if rel.parts[0] != 'calibration-traces':
                raise ValueError(rel)
            rel = Path('traces') / rel.name
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(dest.suffix + '.download')
        digest = hashlib.sha256()
        if 'url' in r:
            print('Reading', rel, flush=True)
            download(r['url'], temp, r['size'], rel.suffix == '.gz')
            with temp.open('rb') as f:
                for block in iter(lambda: f.read(BLOCK), b''):
                    digest.update(block)
        else:
            with temp.open('wb') as f:
                while f.tell() < r['size']:
                    if current is None:
                        current = next(stream)
                    block = current.read(min(BLOCK, r['size'] - f.tell()))
                    if not block:
                        current = None
                        continue
                    digest.update(block)
                    f.write(block)
        if digest.hexdigest() != r['sha256']:
            raise ValueError('SHA-256 mismatch for ' + str(rel))
        temp.chmod(int(r['mode'], 8))
        temp.replace(dest)
    if current is not None and (current.read(1) or next(stream, None) is not None):
        raise ValueError('Extra CUDA input bytes')


if __name__ == '__main__':
    restore(json.loads(Path(__file__).with_name('inputs.json').read_text()), Path(sys.argv[1]))
