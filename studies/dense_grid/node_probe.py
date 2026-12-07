"""Time the actual denoiser and optimizer dimensions on a Slurm compute node."""
import json
import os
import platform
import sys
import time
import torch
from plunger_bc.policy import DiffusionPolicy

device=sys.argv[1]
torch.set_num_threads(1)
if device=="cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")
print(json.dumps(dict(node=platform.node(),torch=str(torch.__version__),device=device,
    model=torch.cuda.get_device_name(0) if device=="cuda" else platform.processor(),
    threads=torch.get_num_threads(),job=os.environ.get("SLURM_JOB_ID"))),flush=True)
for w in (32,128,384,1152,3456):
    torch.manual_seed(633023)
    actor=DiffusionPolicy(hidden=w).to(device)
    opt=torch.optim.Adam(actor.parameters(),lr=.0003)
    obs=torch.rand(256,26,device=device)
    start=torch.rand(256,23,device=device)
    actions=torch.rand(256,8,device=device)
    mask=torch.ones_like(actions)
    def step():
        opt.zero_grad(set_to_none=True)
        loss=actor.denoising_loss(actor.encode(obs,start),actions,mask).mean()
        loss.backward()
        opt.step()
    for _ in range(8):step()
    if device=="cuda":torch.cuda.synchronize()
    t=time.monotonic()
    for _ in range(64):step()
    if device=="cuda":torch.cuda.synchronize()
    print(json.dumps(dict(width=w,seconds_per_step=(time.monotonic()-t)/64)),flush=True)
