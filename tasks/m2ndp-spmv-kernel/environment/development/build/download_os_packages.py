"""Acquire the exact Debian build-package closure using bounded anonymous HTTPS."""
from pathlib import Path
import argparse
import hashlib
import json
import os
from public_downloads import download
from safe_artifacts import redact_text

HERE=Path(__file__).resolve().parent

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as inp:
        for block in iter(lambda:inp.read(1024**2),b''):digest.update(block)
    return digest.hexdigest()

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def acquire(root,lock):
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    plan=json.loads(lock.read_text())
    packages=plan['packages']
    if not plan['complete'] or not 1<=len(packages)<=120 or sum(p['bytes'] for p in packages)>256*1024**2:raise ValueError('Package plan bound')
    for item in packages:
        name=item['filename']
        if Path(name).name!=name or not name.endswith('.deb'):raise ValueError('Package path')
        target=root/name;receipt=root/(name+'.json')
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['identity']!=item or not old['complete'] or target.stat().st_size!=item['bytes'] or sha(target)!=item['sha256']:raise ValueError('Cached package changed')
            continue
        if target.exists():raise ValueError('Package has no qualification receipt')
        attempts=[]
        for index,url in enumerate(item['sources']):
            temporary=root/(name+'.source'+str(index))
            try:
                result=download(url,temporary,item['bytes'],item['sha256'])
                if result['bytes']!=item['bytes']:raise ValueError('Package size mismatch')
                temporary.replace(target);attempts.append(result);break
            except Exception as exc:attempts.append({'error':redact_text(str(exc)),'type':type(exc).__name__})
            finally:atomic(root/(name+'-attempts.json'),{'identity':item,'attempts':attempts})
        complete=target.exists() and target.stat().st_size==item['bytes'] and sha(target)==item['sha256']
        atomic(receipt,{'identity':item,'complete':complete,'attempts':attempts})
        if not complete:raise ValueError('Pinned package sources exhausted: '+item['package'])
    atomic(root/'summary.json',{'complete':True,'lock_sha256':sha(lock),'packages':len(packages),'bytes':sum(p['bytes'] for p in packages)})

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--lock',type=Path,default=HERE/'os-packages.json');args=parser.parse_args()
    acquire(args.root,args.lock)
if __name__=='__main__':main()
