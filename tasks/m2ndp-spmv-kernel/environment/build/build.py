"""Build the pinned common simulator from this package and bounded public artifacts."""
from pathlib import Path, PurePosixPath
import argparse
import gzip
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
import time
import zipfile
from public_downloads import download

HERE=Path(__file__).resolve().parent
FORBIDDEN={'.git','.agents','.codex','.aws','__pycache__'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def checked(name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:raise ValueError('Unsafe archive path')
    return p

def inventory(folder):
    return {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}

def extract(archive,name,output):
    """No executable metadata, links, special files, traversal or unbounded extraction."""
    output.mkdir(mode=0o700)
    total=0;retained=0;files=0
    def write(path,size,source):
        nonlocal retained,files
        if FORBIDDEN.intersection(path.parts):return
        if name=='boost' and not (str(path).startswith(('boost/','libs/program_options/src/')) or str(path)=='LICENSE_1_0.txt'):return
        retained+=size;files+=1
        if retained>256*1024**2 or files>30000:raise ValueError('Retained dependency bound')
        target=output/path;target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        if target.exists():raise ValueError('Duplicate archive member')
        with target.open('xb') as out:
            observed=0
            while True:
                b=source.read(min(1024**2,size-observed+1))
                if not b:break
                observed+=len(b)
                if observed>size:raise ValueError('Archive member size mismatch')
                out.write(b)
        if observed!=size:raise ValueError('Truncated archive member')
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            entries=bundle.infolist()
            if len(entries)>100000:raise ValueError('Archive member bound')
            roots={checked(e.filename).parts[0] for e in entries if not e.is_dir()}
            strip=len(roots)==1
            for e in entries:
                p=checked(e.filename);mode=e.external_attr>>16
                if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0,stat.S_IFREG,stat.S_IFDIR)):raise ValueError('Special archive member')
                total+=e.file_size
                if total>1024**3 or e.file_size>64*1024**2:raise ValueError('Dependency archive bound')
                if e.is_dir():continue
                relative=PurePosixPath(*p.parts[1:]) if strip else p
                with bundle.open(e) as source:write(relative,e.file_size,source)
    else:
        with tarfile.open(archive,'r:*') as bundle:
            entries=bundle.getmembers()
            if len(entries)>100000:raise ValueError('Archive member bound')
            for e in entries:
                p=checked(e.name)
                if not (e.isfile() or e.isdir()):raise ValueError('Special archive member')
                total+=e.size
                if total>1024**3 or e.size>64*1024**2:raise ValueError('Dependency archive bound')
                if e.isdir():continue
                relative=PurePosixPath(*p.parts[1:])
                with bundle.extractfile(e) as source:write(relative,e.size,source)
    return inventory(output)

def prepare(root,cache):
    manifest=json.loads((HERE/'source-manifest.json').read_text())
    for n,k in [('source.tar.gz','source_archive_sha256'),('engineering.patch','patch_sha256'),('CMakeLists.txt','portable_cmake_sha256')]:
        if sha(HERE/n)!=manifest[k]:raise ValueError('Package source identity mismatch')
    deps=root/'dependencies';deps.mkdir(exist_ok=True,mode=0o700)
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    lock=json.loads((HERE/'dependencies.json').read_text())
    for d in lock:
        path=cache/(d['name']+'.archive');receipt=cache/(d['name']+'-download.json')
        if not path.exists():atomic(receipt,download(d['url'],path,d['max_bytes'],d['expected_sha256']))
        if path.stat().st_size!=d['archive_bytes'] or sha(path)!=d['expected_sha256']:raise ValueError('Dependency identity mismatch')
        atomic(root/(d['name']+'-download.json'),{
            'identity':d,'archive_bytes':path.stat().st_size,'archive_sha256':d['expected_sha256'],
            'acquisition_receipt':json.loads(receipt.read_text()) if receipt.is_file() else None,
            'scope':'Verified archive identity; acquisition receipt may describe a prior cached download. No current transfer-duration claim.'})
        target=deps/d['name'];record=root/(d['name']+'-source.json')
        if record.exists():
            old=json.loads(record.read_text())
            if old['identity']!=d or inventory(target)!=old['files']:raise ValueError('Prepared dependency changed')
        else:
            if target.exists():raise ValueError('Unfinished dependency; use a new build directory')
            files=extract(path,d['name'],target);atomic(record,{'identity':d,'files':files})
        print('DEPENDENCY',d['name'],d['expected_sha256'],flush=True)
    source=root/'source';record=root/'source-prepared.json'
    if record.exists():
        old=json.loads(record.read_text())
        if old['package_manifest_sha256']!=sha(HERE/'source-manifest.json') or inventory(source)!=old['files']:raise ValueError('Prepared source changed')
        return source,deps
    if source.exists():raise ValueError('Unfinished source; use a new build directory')
    source.mkdir(mode=0o700)
    with tarfile.open(HERE/'source.tar.gz','r:gz') as bundle:
        entries=bundle.getmembers()
        if len(entries)!=len(manifest['files']):raise ValueError('Source file count')
        for e in entries:
            name=str(checked(e.name))
            if not e.isfile() or name not in manifest['files'] or FORBIDDEN.intersection(PurePosixPath(name).parts):raise ValueError('Unexpected source file')
            target=source/name;target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            if e.size!=manifest['files'][name]['bytes'] or target.exists():raise ValueError('Source file size/duplicate')
            with bundle.extractfile(e) as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)
            if sha(target)!=manifest['files'][name]['sha256']:raise ValueError('Source file identity')
    with (root/'patch.log').open('w') as log:
        subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(HERE/'engineering.patch')],cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
    shutil.copyfile(HERE/'CMakeLists.txt',source/'CMakeLists.txt')
    for name,digest in manifest['patched_files_sha256'].items():
        if sha(source/name)!=digest:raise ValueError('Patched source identity mismatch')
    atomic(record,{'package_manifest_sha256':sha(HERE/'source-manifest.json'),'files':inventory(source)})
    return source,deps

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--archives',required=True,type=Path)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--mode',choices=['functional','timing','both'],default='both')
    p.add_argument('--cc',default='cc');p.add_argument('--cxx',default='c++')
    args=p.parse_args();root=args.root.resolve();root.mkdir(parents=True,exist_ok=True,mode=0o700)
    source,deps=prepare(root,args.archives.resolve())
    if args.prepare_only:return
    results=[]
    for mode in (['functional','timing'] if args.mode=='both' else [args.mode]):
        # Generated lexer/parser files are written in a mode-private source copy.
        copy=root/(mode+'-source');build=root/(mode+'-build')
        if copy.exists() or build.exists():raise ValueError('Build already attempted; inspect receipts and use a new build directory')
        shutil.copytree(source,copy)
        command=['cmake','-S',str(copy),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release',
                 '-DCMAKE_C_COMPILER='+args.cc,'-DCMAKE_CXX_COMPILER='+args.cxx,
                 '-DNATIVE_DEPS='+str(deps),'-DMEM_ACCESS_SIZE=32']
        if mode=='timing':command.append('-DPERFORMANCE_BUILD=1')
        for phase,cmd in [('configure',command),('build',['cmake','--build',str(build),'--parallel','2'])]:
            log=root/(mode+'-'+phase+'.log');start=time.monotonic()
            with log.open('w') as out:
                code=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,timeout=900).returncode
            result={'mode':mode,'phase':phase,'exit_code':code,'wall_seconds':time.monotonic()-start,'log_sha256':sha(log)}
            atomic(root/(mode+'-'+phase+'.json'),result);results.append(result)
            print('BUILD_STAGE',mode,phase,code,flush=True)
            if code:raise ValueError('Build stage failed; preserved log and receipt')
        binary=build/'bin'/('FuncSim' if mode=='functional' else 'NDPSim')
        atomic(root/(mode+'-binary.json'),{'binary_sha256':sha(binary),'binary_bytes':binary.stat().st_size,
                                         'libraries':{p.name:sha(p) for p in (build/'lib').glob('*.so')}})
    atomic(root/'build-summary.json',{'package_manifest_sha256':sha(HERE/'source-manifest.json'),'stages':results,'complete':True})

if __name__=='__main__':main()
