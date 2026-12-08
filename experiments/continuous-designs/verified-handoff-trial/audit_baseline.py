from pathlib import Path
from zipfile import ZipFile
import numpy as np, os, torch
from plunger_bc.rollout_evaluation import load,rollout
from plunger_bc.policy import load_policy
from plunger_bc.files import read,digest,record
from studies.atlas_bc.study import panels
root=Path.cwd()
torch.set_num_threads(1)
records=[]
for expert,n in [(4,1000000),(17,10000),(11,10000)]:
    base=root.parent/('atlas-fair-bc-20261207a' if n==1000000 else 'atlas-fair-n10000-20261207a')
    folder=base/'evaluation'/f'expert-{expert:02d}'/'ema'
    checkpoint=base/'fits'/f'expert-{expert:02d}-nearest-s0'/'ema-200000.pt'
    sha=digest(checkpoint)
    assert sha==read(folder/'results.json')['weights']
    model=load_policy(checkpoint)
    with ZipFile(folder/'repeated.zip') as archive:
        starts,ref=load(archive,'starts'),load(archive,'outcomes')
    np.testing.assert_array_equal(starts,panels()[1])
    total=0
    for first in [0,65536,130560]:
        ix=np.arange(first,first+512)
        measured=rollout(model,starts[ix//256],first,noise_seed=871334)[0]
        np.testing.assert_array_equal(ref.ravel()[ix],measured)
        total+=len(ix)
    records.append(dict(expert=expert,baseline_sha256=sha,individually_reproduced_outcomes=total))
record(root/'baseline-audit.json',dict(checkpoints=records))
print(records)
