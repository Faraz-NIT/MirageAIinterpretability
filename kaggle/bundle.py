"""Generate one auditable script per private Kaggle GPU job. Only includes listed sources."""
import sys
import argparse
from pathlib import Path
import json
import shlex
import hashlib
ROOT = Path(__file__).resolve().parents[1]
SOURCES=['assets/fetch.py','assets/prisma.py','manifest.json','load_prisma.py','newdata.py','run_panel.py','score_revision.py','plan.md','contract.md']
JOBS={'rev'+t: (SOURCES,['run_panel.py --token '+t+' --out results/rev'+t]) for t in ('patch','cls')}
CHANGE=SOURCES+['contrast.py','run_contrast.py','decomposition.md']
JOBS.update({'switch'+t:(CHANGE,['run_contrast.py --token '+t+' --out results/switch'+t]) for t in ('patch','cls')})
TRANSFER=SOURCES+['run_transfer.py','transfer.md']
JOBS.update({'move'+t:(TRANSFER,['run_transfer.py --token '+t+' --out results/move'+t]) for t in ('patch','cls')})
def bundle(job, target):
    files, commands=JOBS[job]
    contents={name:(ROOT/name).read_text() for name in files}
    for name,text in contents.items():
        if name.endswith(".py"):compile(text,name,"exec")
    stub = """# Private Kaggle experiment. Source files are embedded verbatim below.
import json, tempfile, time, sys, os, subprocess, shutil, hashlib, platform
from pathlib import Path
import torch, numpy, scipy
assert torch.cuda.is_available(), 'CUDA GPU required'
start = time.time()
work = Path('/kaggle/working')
tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name)
results = root/'results'
results.mkdir()
sources = {}
"""
    for name,code in contents.items():
        stub += "sources[%r] = %r\n" % (name,code)
    stub += "commands = %r\njob = %r\n"%(list(map(shlex.split,commands)),job)
    stub += """
for name, text in sources.items():
    p=root/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(text)
info = dict(gpu=torch.cuda.get_device_name(0),python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,numpy=numpy.__version__,scipy=scipy.__version__,commands=commands,source_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},completed=0)
print(info,flush=True)
for command in commands:
    try:
        subprocess.run([sys.executable,'-u',*command],cwd=root,check=True)
        info['completed'] += 1
    finally:
        info['seconds']=time.time()-start
        (results/(job+'_record.json')).write_text(json.dumps(info,indent=2))
        shutil.make_archive(str(work/job),'zip',results)
        print(job,info['completed'],info['seconds'],flush=True)
"""
    target.write_text(stub)
    print(target.name,hashlib.sha256(target.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',choices=JOBS)
    p.add_argument('target',type=Path)
    opt=p.parse_args()
    bundle(opt.job,opt.target)
