"""Work-stealing CPU pool and restartable single-fit GPU jobs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import shutil
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock, Timeout
from design import ROOT,NAMES,WIDTHS,STEPS,SCENES,digest,record,read
from learning import train,fitdir,open_data
from measure import evaluate,evaldir,make_noise

def stage(dest):
    """One verified read-only local cache for all workers in a Slurm job."""
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    for group,source,manifest in [('data',ROOT/'cache',ROOT/'cache'/'manifest.json'),('eval',ROOT/'noise',ROOT/'noise'/'manifest.json')]:
        info=read(manifest)
        out=dest/group;out.mkdir(exist_ok=True)
        for name,sha in info['files'].items():
            path=out/name
            if path.exists() and digest(path)==sha:continue
            tmp=path.with_suffix('.partial')
            shutil.copyfile(source/name,tmp)
            if digest(tmp)!=sha:raise ValueError(f'Node cache hash mismatch {name}')
            tmp.replace(path)

def signature():
    return digest(ROOT/'design.json')+':'+digest(ROOT/'cache'/'manifest.json')+':'+digest(ROOT/'source.sha256')

def attempt(lock,work):
    lock.parent.mkdir(exist_ok=True,parents=True)
    try:
        with FileLock(lock,timeout=0):
            work()
            return True
    except Timeout:return False

def cpu_work(slot,nproc,scratch):
    torch.set_num_threads(1)
    data=open_data(Path(scratch)/'data')
    noise=np.load(Path(scratch)/'eval/noise.npy',mmap_mode='r')
    sig=signature()
    # Width 1,152 starts first. Rotate ties to reduce filesystem contention.
    names=list(NAMES);k=(int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))*nproc+slot)%len(names)
    names=names[k:]+names[:k]
    prefer_train=slot%4!=3
    rank=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))*(nproc-nproc//4)+slot-slot//4
    first_width=([1152]*20+[384]*12+[128]*8+[32]*8)[rank%48]
    order=[first_width,*[w for w in reversed(WIDTHS[:-1]) if w!=first_width]]
    fits=[(p,w) for w in order for p in names]
    while True:
        def train_available():
            for p,w in fits:
                d=fitdir(p,w)
                if (d/'complete.json').exists():continue
                def run(p=p,w=w,d=d):
                    if not (d/'complete.json').exists():train(p,w,'cpu',data,sig)
                if attempt(d/'train.lock',run):return True
            return False
        def eval_available():
            # Prioritize recent published checkpoints while retaining every old one.
            for p,w in fits:
                d=fitdir(p,w);ed=evaldir(p,w)
                if (ed/'complete.json').exists() or not d.exists():continue
                available={f.stem for f in d.glob('u*.json')}
                finished={f.stem for f in ed.glob('u*.json')}
                if len(finished)==len(STEPS):
                    record(ed/'complete.json',dict(count=len(STEPS),signature=sig))
                    continue
                for step in STEPS:
                    key=f'u{step}'
                    if key in available and key not in finished:
                        if attempt(ed/(key+'.lock'),lambda p=p,w=w,step=step:evaluate(p,w,step,'cpu',noise)):
                            return True
            return False
        did=(train_available() or eval_available()) if prefer_train else eval_available()
        if did:continue
        if all((fitdir(p,w)/'complete.json').exists() and (evaldir(p,w)/'complete.json').exists() for p,w in fits):return
        time.sleep(15+slot%3)

def gpu_work(index,scratch):
    torch.set_num_threads(1)
    w=WIDTHS[-1]
    noise=np.load(Path(scratch)/'eval/noise.npy',mmap_mode='r')
    data=open_data(Path(scratch)/'data');sig=signature()
    # Early checkpoints for every pattern are available before long final fits.
    for stop in (10000,100000,300000,STEPS[-1]):
        for p in NAMES[index::2]:
            d=fitdir(p,w);d.mkdir(exist_ok=True,parents=True)
            ed=evaldir(p,w)
            with FileLock(d/'train.lock',timeout=10):
                def validate(step):
                    if not (ed/f'u{step}.json').exists():evaluate(p,w,step,'cuda',noise)
                for u in STEPS:
                    if (d/f'u{u}.json').exists():validate(u)
                progress=read(d/'progress.json')['updates'] if (d/'progress.json').exists() else 0
                if progress<stop or (stop==STEPS[-1] and not (d/'complete.json').exists()):
                    train(p,w,'cuda',data,sig,on_saved=validate,stop=stop)
                if (d/'complete.json').exists():
                    record(ed/'complete.json',dict(count=len(STEPS),signature=sig))

def main():
    args=sys.argv[1:]
    if args[0]=='noise':
        p=ROOT/'noise/noise.npy';make_noise(p)
        record(p.parent/'manifest.json',dict(files={p.name:digest(p)},shape=list(np.load(p,mmap_mode='r').shape)));return
    if args[0]=='stage':stage(args[1]);return
    if args[0]=='gpu':gpu_work(int(args[1]),args[2]);return
    count=int(args[1])
    if args[0]!='cpu':raise ValueError(args[0])
    with ProcessPoolExecutor(count) as pool:
        jobs=[pool.submit(cpu_work,i,count,args[2]) for i in range(count)]
        try:
            for f in as_completed(jobs):f.result()
        except BaseException:
            traceback.print_exc()
            for proc in pool._processes.values():proc.terminate()
            raise
if __name__=='__main__':main()
