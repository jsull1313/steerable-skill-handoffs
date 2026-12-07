"""Packed, deterministic same-start evaluation and per-checkpoint receipts."""
import os
import time
import tempfile
from pathlib import Path
import numpy as np
import torch
from plunger_bc.evaluation import episode_seed,scene_metrics
from plunger_bc.policy import load_policy
from batched import Batch
from design import ROOT,SCENES,REPEATS,NOISE,X,Y,NAMES,quotas,atomic,record,read,digest
from learning import fitdir

def make_noise(path):
    if path.is_file():return
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:tmp=Path(f.name)
    try:
        a=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(SCENES)*REPEATS,50,9,8))
        for cell in range(len(SCENES)):
            for r in range(REPEATS):
                a[cell*REPEATS+r]=torch.randn((50,9,8),generator=torch.Generator().manual_seed(episode_seed(NOISE,cell,r))).numpy()
        a.flush();del a;tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)

@torch.inference_mode()
def batch_outcomes(model,scenes,noise,repeats=REPEATS):
    env=Batch(scenes,repeats)
    starts=env.raw()/np.float32(2)
    device=model.device
    streamed = callable(noise)
    if not streamed:
        noise=torch.as_tensor(np.array(noise,copy=True)).to(device)
    for i in range(50):
        active=np.flatnonzero(~env.done)
        if not len(active):break
        ids=torch.from_numpy(active).to(device)
        enc=model.encode(env.features()[active],starts[active])
        draw=noise(i, ids) if streamed else noise[ids,i]
        x=draw[:,0]
        for t in reversed(range(8)):
            step=torch.full((len(active),),t,dtype=torch.long,device=device)
            x=model.reverse_mean(enc,x,step)+model.std[t]*draw[:,8-t]
        chunk=x.clamp(-1,1).reshape(-1,4,2).cpu().numpy()
        a=np.zeros((len(env.done),2),'float32')
        for j in range(4):
            a[active]=chunk[:,j];env.step(a)
    if not env.done.all():raise RuntimeError("Unfinished rollout")
    return env.outcome.reshape(len(scenes),repeats)

def evaldir(pattern,width):return ROOT/'evaluation'/f'{pattern}-w{width}'

def evaluate(pattern,width,step,device,noise):
    source=fitdir(pattern,width)/f'u{step}.pt';receipt=read(source.with_suffix('.json'))
    if digest(source)!=receipt['sha256']:raise ValueError("Checkpoint digest mismatch")
    dest=evaldir(pattern,width);dest.mkdir(exist_ok=True,parents=True)
    out=dest/f'u{step}.npz';done=out.with_suffix('.json')
    if done.exists() and read(done)['weights']==receipt['sha256'] and out.exists():return
    model=load_policy(source,device)
    size=64 if device=='cuda' else 8
    parts=[]
    for i in range(0,len(SCENES),size):
        stop=min(len(SCENES),i+size)
        parts.append(batch_outcomes(model,SCENES[i:stop],noise[i*REPEATS:stop*REPEATS]))
    o=np.concatenate(parts).reshape(len(X),len(Y),REPEATS)
    target=quotas()[NAMES.index(pattern)].reshape(len(X),len(Y))/1000
    atomic(out,lambda f:np.savez_compressed(f,outcomes=o,target_right=target,purple=X,plunger=Y))
    record(done,dict(pattern=pattern,width=width,updates=step,weights=receipt['sha256'],at=time.time(),
         data=digest(out),trials=o.size,left=int((o==0).sum()),right=int((o==1).sum()),failed=int((o<0).sum()),
         **scene_metrics(o,target)))
