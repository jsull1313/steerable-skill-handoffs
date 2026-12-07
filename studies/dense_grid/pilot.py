"""Compute-node integration test covering data reconstruction, restart and policy replay."""
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from plunger_bc.evaluation import evaluate_batch,episode_seed
from plunger_bc.expert import expert_episode
from plunger_bc.environment import PlungerEnv
from batched import Batch
from design import SEED,SCENES,DYNAMIC,NOISE,ROOT,record
from data import collect_cell
from learning import build,update
from measure import batch_outcomes
from parity import check

def main(device):
    check();torch.set_num_threads(1)
    cell=1919;per=16
    packed=collect_cell(cell,per)
    ends=np.r_[0,packed['duration'].cumsum(dtype='int64')]
    data={**packed,'ends':ends,'starts':packed['start'][None,:]}
    model,opt,rng,no=build(128,device)
    nr=np.array([5])
    for _ in range(7):update(model,opt,rng,no,data,nr,per)
    import io
    blob=io.BytesIO()
    torch.save((model.state_dict(),opt.state_dict(),rng.bit_generator.state,no.get_state()),blob)
    for _ in range(4):update(model,opt,rng,no,data,nr,per)
    other,o,r,n=build(128,device)
    blob.seek(0);weights,optimizer,er,dr=torch.load(blob,weights_only=True,map_location='cpu')
    other.load_state_dict(weights);o.load_state_dict(optimizer);r.bit_generator.state=er;n.set_state(dr)
    for _ in range(4):update(other,o,r,n,data,nr,per)
    for k,v in model.state_dict().items():torch.testing.assert_close(v,other.state_dict()[k],rtol=0,atol=0)
    cells=[0,1919,1920,3839];reps=4
    noise=np.stack([torch.randn((50,9,8),generator=torch.Generator().manual_seed(episode_seed(NOISE,c,j))).numpy() for c in cells for j in range(reps)])
    model=model.cpu();scenes=[SCENES[i] for i in cells]
    np.testing.assert_array_equal(batch_outcomes(model,scenes,noise,reps),evaluate_batch(model,scenes,cells,reps,NOISE))
    # Exercise both the timed dense training kernel and the full denoising/evaluation path.
    w=3456 if device=='cuda' else 1152
    model,opt,rng,no=build(w,device)
    t=time.monotonic()
    for _ in range(40):update(model,opt,rng,no,data,nr,per)
    if device=='cuda':torch.cuda.synchronize()
    secs=(time.monotonic()-t)/40
    t=time.monotonic();out=batch_outcomes(model,scenes,noise,reps)
    result=dict(device=device,width=w,measured_train_step=secs,small_eval_seconds=time.monotonic()-t,
                outcomes=out.tolist(),torch=str(torch.__version__),restart='bit-identical',physics='exact')
    record(ROOT/'pilot'/f'{device}.json',result)
    print(result,flush=True)
if __name__=='__main__':main(sys.argv[1])
