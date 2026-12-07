"""Frozen design and atomic artifact helpers for the 60 by 64 benchmark."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from plunger_bc.datasets import PATTERNS
from plunger_bc.distributions import candidate_maps, gradual_maps
from plunger_bc.environment import Scene

ROOT = Path(os.environ.get("PLUNGER_RUN", "outputs/dense-grid")).resolve()
BAND=np.linspace(.32,.95,30)
X=np.r_[-BAND[::-1],BAND]
Y=np.linspace(-.93,.93,64)
SCENES=[Scene(x,y) for x in X for y in Y]
WIDTHS=(32,128,384,1152,3456)
STEPS=tuple(1000*i for i in (1,5,10,15,20,30,40,50,75,100,125,150,175,200,250,300,*range(350,1001,50)))
NAMES=(*PATTERNS,'constant-50','constant-90','constant-99','constant-999','left-pocket','scattered-left')
PER_SIDE=1000
REPEATS=32
DYNAMIC=(0,1,15,16)
SEED=723042
NOISE=884580

def quotas():
    fields=[m.T for _,_,m in candidate_maps(X,Y,tile=(6,8))+gradual_maps(X,Y)]
    i,j=np.indices((len(X),len(Y)))
    fields.extend([np.full(i.shape,p) for p in (.5,.9,.99,.999)])
    fields.extend([~((i>=30)&(i<42)&(j>=32)), (i-j)%10!=0])
    q=np.rint(np.stack(fields)*1000).astype(np.int16)
    np.testing.assert_array_equal(q.sum((1,2)),3840*np.array([*[500]*14,500,900,990,999,900,900]))
    return q.reshape(20,-1)

def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def atomic(path,writer):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:writer(f)
        except BaseException:
            tmp.unlink(missing_ok=True);raise
    tmp.replace(path)

def record(path,obj):
    atomic(path,lambda f:f.write((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()))

def read(p):
    return json.loads(Path(p).read_text())

def describe():
    obj=dict(purple=X.tolist(),plunger=Y.tolist(),patterns=NAMES,widths=WIDTHS,updates=STEPS,per_side=PER_SIDE,
        selected=1000,rollouts=32,expert_seed=SEED,noise_seed=NOISE,initialization_seed=633023,sampler_seed=633024,
        corruption_seed=633028,learning_rate=.0003,batch=256,quotas_sha256=hashlib.sha256(quotas().tobytes()).hexdigest(),
        grid_order="purple-major; within scene, left then right, then replicate",broad_checkerboard_tile=[6,8],
        pocket="12 innermost positive-purple columns and 32 positive-plunger rows",scattered="left when (purple_index - plunger_index) % 10 == 0")
    if (ROOT/'design.json').exists() and read(ROOT/'design.json')!=json.loads(json.dumps(obj)):
        raise RuntimeError("Existing run has different design")
    record(ROOT/'design.json',obj)
    atomic(ROOT/'right_counts.npy',lambda f:np.save(f,quotas()))
