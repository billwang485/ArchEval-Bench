"""Build-only, pinned MemBen trace acquisition and complete checked format port.

All records retain their order, nonmemory count and read/write association.
Signed addresses in [-2**55,2**55) are relabelled into the low 56 bits, leaving
RamulatorSharp's top-byte process tag free. Both source and output text hashes
are checked; incompatible formats and partial traces are never accepted.
"""
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
import urllib.request

CHUNK = 1 << 20
MAX_ARCHIVE_BYTES = 1 << 30
MAX_SOURCE_BYTES = 4 << 30
MAX_LINE_BYTES = 256
ADDRESS_MASK = (1 << 56) - 1
NAME = re.compile(r'[a-z0-9][a-zA-Z0-9_-]*\Z')
DIGEST = re.compile(r'[0-9a-f]{64}\Z')
DECIMAL = re.compile(rb'-?[0-9]+\Z')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checked_hash(value):
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise ValueError('invalid pinned SHA-256')
    return value


def member_name(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ValueError('invalid archive member name')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('unsafe archive member path')
    return str(path)


def fetch_archive(entry, cache):
    path = cache / (entry['name'] + '.tar.gz')
    expected = checked_hash(entry['archive_sha256'])
    if path.exists():
        if path.stat().st_size > MAX_ARCHIVE_BYTES or sha256(path) != expected:
            raise ValueError('cached MemBen archive digest/size mismatch: ' + entry['name'])
        return path
    # Never expose a partial download as a reusable archive.
    fd, temporary = tempfile.mkstemp(prefix='.download-', dir=cache)
    try:
        digest = hashlib.sha256()
        total = 0
        with os.fdopen(fd, 'wb') as output, urllib.request.urlopen(entry['url'], timeout=120) as source:
            while chunk := source.read(CHUNK):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise ValueError('MemBen archive exceeds build bound')
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError('downloaded MemBen archive digest mismatch: ' + entry['name'])
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def canonical_record(line):
    if not line or len(line) > MAX_LINE_BYTES:
        raise ValueError('empty or oversized MemBen record')
    fields = line.split()
    if len(fields) not in (2, 3) or any(not DECIMAL.fullmatch(field) for field in fields):
        raise ValueError('unsupported MemBen record grammar')
    values = [int(field) for field in fields]
    nonmemory, addresses = values[0], values[1:]
    if not 0 <= nonmemory <= 2147483647:
        raise ValueError('nonmemory instruction count outside Int32 range')
    if any(not -(1 << 55) <= address < (1 << 55) for address in addresses):
        raise ValueError('address outside injective signed-56 conversion domain')
    result = (' '.join(map(str, [nonmemory, *(address & ADDRESS_MASK for address in addresses)])) + '\n').encode('ascii')
    return result, len(addresses) - 1, sum(address < 0 for address in addresses)


def repack(entry, archive, destination):
    expected_source_bytes = entry['source_bytes']
    if type(expected_source_bytes) is not int or not 0 < expected_source_bytes <= MAX_SOURCE_BYTES:
        raise ValueError('source size outside build bound')
    expected_member = member_name(entry['member'])
    source_hash = checked_hash(entry['source_text_sha256'])
    output_hash = checked_hash(entry['text_sha256'])
    output = destination / (entry['name'] + '.gz')
    fd, temporary = tempfile.mkstemp(prefix='.trace-', dir=destination)
    os.close(fd)
    try:
        found = False
        count = size = writes = negatives = 0
        incoming = hashlib.sha256()
        outgoing = hashlib.sha256()
        with tarfile.open(archive, 'r|gz') as tar:
            for index, member in enumerate(tar):
                if index >= 16:
                    raise ValueError('too many archive members')
                name = member_name(member.name)
                if member.isdir():
                    continue
                if not member.isfile() or name != expected_member or found:
                    raise ValueError('unexpected or unsafe MemBen archive member')
                if member.size != expected_source_bytes:
                    raise ValueError('MemBen member size mismatch')
                found = True
                buffer = bytearray()
                with tar.extractfile(member) as source, open(temporary, 'wb') as raw:
                    with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=1) as target:
                        while line := source.readline(MAX_LINE_BYTES + 1):
                            incoming.update(line)
                            size += len(line)
                            canonical, write, negative = canonical_record(line)
                            count += 1
                            writes += write
                            negatives += negative
                            outgoing.update(canonical)
                            buffer.extend(canonical)
                            if len(buffer) >= CHUNK:
                                target.write(buffer)
                                buffer.clear()
                        target.write(buffer)
        if not found or size != expected_source_bytes or incoming.hexdigest() != source_hash:
            raise ValueError('MemBen source content hash/length mismatch')
        if outgoing.hexdigest() != output_hash:
            raise ValueError('MemBen canonical content hash mismatch')
        if (count, writes, negatives) != (entry['reads'], entry['writes'], entry['negative_addresses']):
            raise ValueError('MemBen record counts mismatch')
        os.replace(temporary, output)
        return {'name': entry['name'], 'records': count, 'writes': writes,
                'negative_addresses': negatives, 'source_text_sha256': source_hash,
                'text_sha256': output_hash, 'gzip_sha256': sha256(output)}
    finally:
        Path(temporary).unlink(missing_ok=True)


def prepare_traces(destination, manifest, archives=None, workers=4):
    destination, manifest = Path(destination), Path(manifest)
    config = json.loads(manifest.read_text())
    if config.get('format_version') != 1 or config.get('conversion') != 'signed56-v1':
        raise ValueError('unsupported MemBen conversion manifest')
    commit = config['upstream_commit']
    if not isinstance(commit, str) or not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('MemBen source revision must be pinned')
    entries = config['traces']
    if not isinstance(entries, list) or not 1 <= len(entries) <= 256:
        raise ValueError('invalid trace pool size')
    names = set()
    for entry in entries:
        name, family = entry['name'], entry['family']
        if not isinstance(name, str) or not NAME.fullmatch(name) or name in names:
            raise ValueError('invalid or duplicate trace output name')
        if not isinstance(family, str) or not NAME.fullmatch(family):
            raise ValueError('invalid trace family path')
        names.add(name)
        expected_url = f'https://raw.githubusercontent.com/CMU-SAFARI/MemBen/{commit}/{family}/{name}.tar.gz'
        if entry['url'] != expected_url:
            raise ValueError('trace URL is not pinned to the declared MemBen revision')
    license_file = manifest.with_name('MemBen-LICENSE.txt')
    if sha256(license_file) != checked_hash(config['license_sha256']):
        raise ValueError('MemBen license digest mismatch')
    destination.mkdir(parents=True, exist_ok=True)
    cache = Path(archives or '/tmp/memben-archives')
    cache.mkdir(parents=True, exist_ok=True)
    def one(entry):
        return repack(entry, fetch_archive(entry, cache), destination)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, entries))
    shutil.copy2(license_file, destination / 'LICENSE')
    (destination / 'provenance.json').write_text(json.dumps({
        'manifest_sha256': sha256(manifest), 'upstream_commit': commit,
        'conversion': config['conversion'], 'traces': results}, indent=2) + '\n')
    return results
