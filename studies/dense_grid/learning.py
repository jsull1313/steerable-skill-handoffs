"""Matched episode-uniform learning from exact, shared demonstration features."""
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch

from plunger_bc.policy import DiffusionPolicy
from design import ROOT,DYNAMIC,SCENES,NAMES,STEPS,atomic,record,read,digest,quotas

def open_data(cache):
    return {p.stem:np.load(p,mmap_mode='r') for p in Path(cache).glob('*.npy') if p.name!='noise.npy'}

def sample(data,nr,rng,per=1000,episode_pool=None):
    if episode_pool is None:
        slot=rng.integers(0,len(nr)*per,size=256)
        cell=slot//per;within=slot%per
        # Selected IDs are the first left and first right replicates at each scene.
        episode=cell*2*per+within+np.where(within>=per-nr[cell],nr[cell],0)
    else:
        episode=episode_pool[rng.integers(len(episode_pool),size=256)]
        cell=episode//(2*per)
    ends=data['ends'];anchors=rng.integers(ends[episode],ends[episode+1])
    obs=data['templates'][data['template_id'][anchors]]
    obs[:,DYNAMIC]=data['dynamic'][anchors]
    rows=anchors[:,None]+np.arange(4)
    stop=ends[episode+1,None];mask=np.repeat(rows<stop,2,axis=1)
    a=data['actions'][np.minimum(rows,stop-1)].reshape(-1,8)
    return obs,data['starts'][cell],a,mask

def build(width,device):
    torch.manual_seed(633023)
    model=DiffusionPolicy(hidden=width).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    return model,optimizer,np.random.default_rng(633024),torch.Generator(device='cpu').manual_seed(633028)

def update(model,opt,episode_rng,noise_rng,data,nr,per=1000,episode_pool=None):
    obs,starts,actions,mask=sample(data,nr,episode_rng,per,episode_pool)
    device=model.device
    encoded=model.encode(obs,starts)
    actions=torch.from_numpy(actions).to(device);mask=torch.from_numpy(mask).to(device)
    # Generate the same corruption stream for CPU and CUDA fits, independent of width.
    t=torch.randint(8,(len(obs),),generator=noise_rng).to(device)
    eps=torch.randn(actions.shape,generator=noise_rng).to(device)
    noisy=model.signal[t,None]*actions+model.noise[t,None]*eps
    loss=(((model.clean(encoded,noisy,t)-actions).square()*mask).sum(-1)/mask.sum(-1)).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward();opt.step()
    return loss

def fitdir(pattern,width):
    return ROOT/'fits'/f'{pattern}-w{width}'

def train(pattern,width,device,data,signature,on_saved=None,stop=None,*,episode_pool=None,milestones=STEPS):
    folder=fitdir(pattern,width);folder.mkdir(parents=True,exist_ok=True)
    nr=quotas()[NAMES.index(pattern)].astype('int64') if episode_pool is None else None
    model,opt,rng,noise=build(width,device)
    cursor=0
    state=folder/'resume.pt'
    if state.exists():
        obj=torch.load(state,map_location='cpu',weights_only=True)
        if obj['signature']!=signature or obj['width']!=width or obj['pattern']!=pattern:
            raise ValueError("Incompatible resume state")
        model.load_state_dict(obj['actor']);opt.load_state_dict(obj['optimizer'])
        rng.bit_generator.state=obj['episode_rng'];noise.set_state(obj['noise_rng']);cursor=obj['updates']
        del obj
    def publish(step):
        weight=folder/f'u{step}.pt';receipt=weight.with_suffix('.json')
        if not receipt.exists():
            atomic(weight,lambda f:torch.save(dict(actor_config=model.cfg,actor=model.state_dict()),f))
            record(receipt,dict(pattern=pattern,width=width,updates=step,sha256=digest(weight),signature=signature,device=device))
        elif digest(weight)!=read(receipt)['sha256']:raise ValueError(f'Weight integrity error {weight}')
        if on_saved:on_saved(step)
    stop=milestones[-1] if stop is None else stop
    if stop not in milestones:raise ValueError("Stage must end at a saved milestone")
    if cursor in milestones:publish(cursor)
    for step in range(cursor+1,stop+1):
        loss=update(model,opt,rng,noise,data,nr,episode_pool=episode_pool)
        if step in milestones or step%12000==0:
            if not torch.isfinite(loss).item() or not all(v.isfinite().all().item() for v in model.parameters()):raise ValueError("Nonfinite fit")
            atomic(state,lambda f:torch.save(dict(signature=signature,pattern=pattern,width=width,updates=step,
                  actor=model.state_dict(),optimizer=opt.state_dict(),episode_rng=rng.bit_generator.state,
                  noise_rng=noise.get_state()),f))
            if step in milestones:publish(step)
        if step%1000==0 or step==1:
            record(folder/'progress.json',dict(updates=step,at=time.time(),device=device,host=socket.gethostname(),loss=loss.item()))
    if stop!=milestones[-1]:return
    if not all((folder/f'u{u}.json').is_file() for u in milestones):raise ValueError("Missing checkpoint")
    record(folder/'complete.json',dict(signature=signature,updates=milestones[-1],at=time.time()))
