"""Lossless, bounded content-addressed storage for private author experiment files."""
import gzip
import errno
import hashlib
import json
from pathlib import Path
import re

CHUNK_BYTES=4*1024**2
MAX_FILE_BYTES=2*1024**3
HEX=re.compile(r'[0-9a-f]{64}\Z')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(CHUNK_BYTES),b''):h.update(block)
    return h.hexdigest()


def atomic(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('x') as stream:stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def read_chunk(store,chunk):
    key=chunk['sha256'];size=chunk['bytes']
    if not HEX.fullmatch(key) or type(size) is not int or not 0<size<=CHUNK_BYTES:raise ValueError('chunk_identity')
    path=Path(store)/(key+'.gz')
    if path.is_symlink() or path.stat().st_size!=chunk['gzip_bytes'] or digest(path)!=chunk['gzip_sha256']:raise ValueError('compressed_chunk_identity')
    with gzip.open(path,'rb') as stream:
        block=stream.read(CHUNK_BYTES+1)
    if len(block)!=size or hashlib.sha256(block).hexdigest()!=key:raise ValueError('chunk_content_identity')
    return block


def verify(store,record,out=None):
    if record.get('schema_version')!=1 or not HEX.fullmatch(record['sha256']):raise ValueError('file_identity')
    if type(record['bytes']) is not int or not 0<=record['bytes']<=MAX_FILE_BYTES:raise ValueError('file_size')
    if len(record['chunks'])>(MAX_FILE_BYTES+CHUNK_BYTES-1)//CHUNK_BYTES:raise ValueError('chunk_count')
    h=hashlib.sha256();size=0
    for chunk in record['chunks']:
        block=read_chunk(store,chunk);size+=len(block)
        if size>record['bytes']:raise ValueError('file_expansion_bound')
        h.update(block)
        if out is not None:out.write(block)
    if size!=record['bytes'] or h.hexdigest()!=record['sha256']:raise ValueError('file_content_identity')
    return True


def archive(path,store):
    """Return a verified recipe. Caller persists it before removing a raw file."""
    path=Path(path);store=Path(store)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>MAX_FILE_BYTES:raise ValueError('source_file_bound')
    store.mkdir(mode=0o700,parents=True,exist_ok=True)
    chunks=[];h=hashlib.sha256();size=0
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(CHUNK_BYTES),b''):
            h.update(block);size+=len(block)
            if size>MAX_FILE_BYTES:raise ValueError('source_growth_bound')
            key=hashlib.sha256(block).hexdigest();target=store/(key+'.gz')
            if not target.exists():
                tmp=target.with_suffix('.partial')
                with tmp.open('xb') as raw:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as output:output.write(block)
                tmp.replace(target)
            chunk={'sha256':key,'bytes':len(block),'gzip_bytes':target.stat().st_size,'gzip_sha256':digest(target)}
            if read_chunk(store,chunk)!=block:raise ValueError('archive_roundtrip')
            chunks.append(chunk)
    record={'schema_version':1,'sha256':h.hexdigest(),'bytes':size,'chunks':chunks}
    verify(store,record)
    if digest(path)!=record['sha256'] or path.stat().st_size!=size:raise ValueError('source_changed_during_archive')
    return record


def restore(store,record,destination):
    """Create only a new file, and publish it only after complete verification."""
    path=Path(destination)
    if path.exists() or path.is_symlink():raise ValueError('restore_destination_exists')
    tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('xb') as stream:verify(store,record,stream)
    tmp.replace(path)


def archive_files(folder,store,names):
    folder=Path(folder)
    if (folder/'archive.json').exists() or (folder/'archive-intent.json').exists():raise ValueError('archive_already_attempted')
    if len(set(names))!=len(names) or any(Path(n).name!=n or n in ('.','..') for n in names):raise ValueError('archive_names')
    records={name:archive(folder/name,store) for name in names}
    intent={'schema_version':1,'files':records,'reason':'lossless verified chunk storage; retain all failed/successful input/output bytes'}
    atomic(folder/'archive-intent.json',intent)
    for name,record in records.items():
        if digest(folder/name)!=record['sha256']:raise ValueError('source_changed_before_unlink')
        (folder/name).unlink()
    atomic(folder/'archive.json',intent)
    return intent


def persist_case(folder, store, names, receipt, archiver=archive_files):
    """An evidence-storage failure cannot erase an already established loss.

    Save known invalidity before archival. Only explicit storage-capacity errors
    in this optional compression step can preserve that classification. Valid
    executions and unrelated trusted faults still require successful evidence.
    Raw files and any verified archive intent/chunks remain at their paths.
    """
    folder = Path(folder)
    if type(receipt.get('valid')) is not bool:
        raise ValueError('case_validity')
    if not receipt['valid']:
        atomic(folder / 'result.json', receipt)
    try:
        archiver(folder, store, names)
    except OSError as exc:
        if receipt['valid'] or exc.errno not in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG):
            raise
        failure = {'type': type(exc).__name__, 'errno': exc.errno,
                   'status': 'known_invalid_evidence_storage_incomplete',
                   'evidence_preserved': 'Original files and any archive intent/chunks retained in place.'}
        atomic(folder / 'archive-failure.json', failure)
        receipt['archive_failure'] = failure
    receipt['artifacts_sha256'] = {
        p.name: digest(p) for p in folder.iterdir()
        if p.is_file() and p.name != 'result.json'}
    atomic(folder / 'result.json', receipt)
    return receipt
