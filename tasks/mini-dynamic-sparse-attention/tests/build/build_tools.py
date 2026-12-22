import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

manifest=json.loads(Path('/opt/toolchain.json').read_text())
source=Path('/opt/src');source.mkdir()

def run(argv,cwd=None):
    subprocess.run(argv,cwd=cwd,check=True)

for name in ('cudd','fmt','yosys','verilator','opensta'):
    item=manifest[name];folder=source/name
    run(['git','init',str(folder)])
    run(['git','remote','add','origin',item['url']],folder)
    run(['git','fetch','--depth','1','origin',item['commit']],folder)
    run(['git','checkout','--detach','FETCH_HEAD'],folder)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=folder,text=True).strip()==item['commit']
    run(['git','submodule','update','--init','--recursive'],folder)
    if name=='cudd':
        run(['autoreconf','-fi'],folder)
        run(['./configure','--prefix=/usr/local','--enable-shared','--enable-obj'],folder)
        run(['make','-j2'],folder);run(['make','install'],folder)
        run(['ldconfig'])
    elif name=='fmt':
        continue  # Built as OpenSTA's pinned local FetchContent source.
    elif name=='yosys':
        run(['make','config-gcc'],folder);run(['make','-j2'],folder);run(['make','install'],folder)
    elif name=='verilator':
        run(['autoconf'],folder);run(['./configure'],folder);run(['make','-j2'],folder);run(['make','install'],folder)
    else:
        run(['cmake','-S','.', '-B','build','-DBUILD_TESTS=OFF','-DUSE_TCL_READLINE=OFF','-DCUDD_DIR=/usr/local','-DFETCHCONTENT_SOURCE_DIR_FMT=/opt/src/fmt'],folder)
        run(['cmake','--build','build','-j2'],folder);run(['cmake','--install','build'],folder)
    # Retain source and licenses in the image for the installed EDA tools.

pdk=Path('/opt/pdk');pdk.mkdir()
item=manifest['liberty'];data=urllib.request.urlopen(item['url']).read()
assert hashlib.sha256(data).hexdigest()==item['sha256']
(pdk/'NangateOpenCellLibrary_typical.lib').write_bytes(data)
(pdk/'LICENSE').write_bytes(urllib.request.urlopen(item['license_url']).read())
versions={name:subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip() for name,args in {
 'yosys':['yosys','-V'],'verilator':['verilator','--version'],'opensta':['sta','-version'],
 'packages':['dpkg-query','-W']}.items()}
Path('/opt/tool-versions.json').write_text(json.dumps(versions,indent=2)+'\n')
