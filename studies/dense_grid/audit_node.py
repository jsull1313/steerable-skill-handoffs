"""Final staging pilot using full production cache and a recorded successful policy."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from plunger_bc.evaluation import evaluate_batch
from plunger_bc.policy import load_policy,DiffusionPolicy
from design import ROOT,SCENES,NOISE,record,quotas
from learning import open_data,build,update
from measure import batch_outcomes
from data import verify_cache

def run(device, staged=None):
    torch.set_num_threads(1)
    cache=ROOT/'cache'
    d=open_data(Path(staged)/'data' if staged else cache);m=__import__('json').loads((cache/'manifest.json').read_text())
    assert m['episodes']==7680000 and len(d['ends'])==7680001 and int(d['ends'][-1])==m['transitions']
    policy=load_policy(ROOT/'pilot/reference.pt')
    noise=np.load(Path(staged)/'eval/noise.npy' if staged else ROOT/'noise/noise.npy',mmap_mode='r')
    cells=[0,1391,1920,3839]
    scenes=[SCENES[i] for i in cells]
    data=np.concatenate([noise[i*32:i*32+32] for i in cells])
    truth=evaluate_batch(policy,scenes,cells,32,NOISE)
    np.testing.assert_array_equal(batch_outcomes(policy,scenes,data),truth)
    assert np.any(truth==0) and np.any(truth==1)
    with torch.no_grad():
        wide=DiffusionPolicy(hidden=3456 if device=='cuda' else 1152)
        for k in [0,2,4]:
            a,b=policy.head[k],wide.head[k];b.weight.zero_();b.bias.zero_()
            b.weight[:a.out_features,:a.in_features].copy_(a.weight);b.bias[:a.out_features].copy_(a.bias)
        wide=wide.to(device)
    ns=64 if device=='cuda' else 8
    t=time.monotonic();res=batch_outcomes(wide,SCENES[:ns],noise[:ns*32]);tim=time.monotonic()-t
    model,opt,rng,no=build(wide.cfg['hidden'],device)
    q=quotas()[0].astype('int64')
    for i in range(12):update(model,opt,rng,no,d,q)
    if device=='cuda':torch.cuda.synchronize()
    t=time.monotonic()
    for i in range(100):update(model,opt,rng,no,d,q)
    if device=='cuda':torch.cuda.synchronize()
    rates=dict(device=device,width=wide.cfg['hidden'],training_step=(time.monotonic()-t)/100,eval_batch_s=tim,
          batch_scenes=ns,eval_success=int((res>=0).sum()),reference_128_match=True,episodes=m['episodes'])
    basename='staged' if staged else 'full'
    record(ROOT/'pilot'/f'{basename}-{device}.json',rates);print(rates,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
