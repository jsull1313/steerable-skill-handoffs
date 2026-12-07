"""Collect complete demonstrations, then build a shared lossless random-access cache."""
import os
import tempfile
from pathlib import Path
import numpy as np
from plunger_bc.environment import PlungerEnv
from plunger_bc.expert import expert_episode
from design import ROOT, SCENES, X, Y, PER_SIDE, DYNAMIC, SEED, atomic,digest,record,read

KEYS=('dynamic','template_id','actions','templates','duration','start')

def collect_cell(cell,per_side=PER_SIDE):
    scene=SCENES[cell]
    from batched import Batch,RW,PW,T
    from plunger_bc.environment import UNIT
    b=Batch([scene],2*per_side)
    start=b.raw()[0]/np.float32(2)
    right=np.repeat([0,1],per_side)
    side=2*right-1
    random=np.empty((len(side),3))
    for i in range(len(side)):
        rng=np.random.default_rng([SEED,cell,int(right[i]),i%per_side])
        random[i]=[rng.uniform(.12,.92),rng.uniform(-.9,.9),rng.uniform(.78,1.)]
    offset=b.purple[0]+PW/2-UNIT
    near=PlungerEnv.target_width/2+RW/2
    far=np.where(side*offset>0,min(.34,abs(offset)-RW/2-PW/2),.34)
    park=UNIT+side*(near+random[:,0]*(far-near))
    grip=UNIT+random[:,1]*(RW/2-PlungerEnv.cup_radius)
    speed=random[:,2]
    history=[];commands=[];masks=[]
    while not b.done.all():
        error=np.where(b.hold,park-(b.red+RW/2),grip-b.x)
        dx=np.clip(error/PlungerEnv.max_dx,-speed,speed).astype('float32')
        overshoot=np.abs(dx.astype('float64')*PlungerEnv.max_dx)>np.abs(error)
        dx[overshoot]=np.nextafter(dx[overshoot],np.float32(0))
        reached=np.abs(error-dx.astype('float64')*PlungerEnv.max_dx)<=1e-8
        idle=b.phase==0
        a=np.column_stack([np.where(idle,dx,0),np.where(idle,np.where((~b.hold)==reached,1.,-1.),np.where(b.op==1,1.,-1.))]).astype('float32')
        history.append(b.features());commands.append(a);masks.append(~b.done)
        b.step(a)
    np.testing.assert_array_equal(b.outcome,right)
    mask=np.stack(masks,axis=1)
    values=np.stack(history,axis=1)[mask]
    actions=np.stack(commands,axis=1)[mask]
    durations=b.steps
    final=b.features()
    ends=np.r_[0,durations.cumsum()]
    # Independently regenerate one exact Gym trajectory per side in every scene.
    with PlungerEnv() as env:
        for r in (0,1):
            rep=cell%per_side;k=r*per_side+rep
            oo,aa,ss,ff=expert_episode(env,scene,2*r-1,np.random.default_rng([SEED,cell,r,rep]))
            np.testing.assert_array_equal(oo,values[ends[k]:ends[k+1]])
            np.testing.assert_array_equal(aa,actions[ends[k]:ends[k+1]])
            np.testing.assert_array_equal(ss,start)
            np.testing.assert_array_equal(ff,final[k])
    variable=values[:,DYNAMIC].copy()
    static=values.copy()
    static[:,DYNAMIC]=0
    # Byte keys avoid sorting 26 individual floating-point columns.
    keys=static.view(np.dtype((np.void,static.shape[1]*4))).ravel()
    _,first,codes=np.unique(keys,return_index=True,return_inverse=True)
    templates=static[first]
    if len(templates)>65535:raise ValueError("Template index overflow")
    proof=templates[codes];proof[:,DYNAMIC]=variable
    np.testing.assert_array_equal(proof,values)
    return dict(dynamic=variable,template_id=codes.astype('uint16'),actions=actions,
                templates=templates,duration=np.array(durations,'uint8'),start=start,final=np.array(final))

def collect_row(row):
    dest=ROOT/'demonstrations'
    receipts=[]
    for cell in range(row*len(Y),(row+1)*len(Y)):
        p=dest/f'{cell:04}.npz';r=p.with_suffix('.json')
        if not (r.exists() and p.exists() and read(r)['sha256']==digest(p)):
            a=collect_cell(cell)
            atomic(p,lambda f:np.savez_compressed(f,**a))
            record(r,dict(cell=cell,episodes=len(a['duration']),steps=len(a['actions']),templates=len(a['templates']),sha256=digest(p)))
        receipts.append(read(r))
    record(ROOT/'rows'/f'{row:02}.json',receipts)

def merge():
    path=ROOT/'cache'
    if path.exists():
        verify_cache(path);return
    meta=[r for i in range(len(X)) for r in read(ROOT/'rows'/f'{i:02}.json')]
    if [r['cell'] for r in meta]!=list(range(len(SCENES))) or any(r['episodes']!=2000 for r in meta):raise ValueError("Incomplete collection")
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        stage=Path(td)/'cache';stage.mkdir()
        nt=sum(r['steps'] for r in meta); nk=sum(r['templates'] for r in meta)
        shapes=dict(dynamic=(nt,4),actions=(nt,2),template_id=(nt,),templates=(nk,26),ends=(len(meta)*2000+1,),starts=(len(meta),23))
        types=dict(template_id='int32',ends='int64')
        a={k:np.lib.format.open_memmap(stage/f'{k}.npy',mode='w+',dtype=types.get(k,'float32'),shape=v) for k,v in shapes.items()}
        t=s=0;a['ends'][0]=0
        for r in meta:
            cell=r['cell'];p=ROOT/'demonstrations'/f'{cell:04}.npz'
            if digest(p)!=r['sha256']:raise ValueError(f'Damaged demonstration file {cell}')
            with np.load(p) as f:
                end=t+r['steps'];sk=s+r['templates']
                a['dynamic'][t:end]=f['dynamic'];a['actions'][t:end]=f['actions']
                a['template_id'][t:end]=f['template_id'].astype('int32')+s
                a['templates'][s:sk]=f['templates'];a['starts'][cell]=f['start']
                a['ends'][cell*2000+1:(cell+1)*2000+1]=t+f['duration'].cumsum(dtype='int64')
                assert a['ends'][(cell+1)*2000]==end
                t,s=end,sk
        for v in a.values():v.flush()
        record(stage/'manifest.json',dict(episodes=len(meta)*2000,transitions=nt,source_design=digest(ROOT/'design.json'),
                                          files={p.name:digest(p) for p in sorted(stage.glob('*.npy'))}))
        stage.rename(path)

def verify_cache(path):
    m=read(path/'manifest.json')
    if m['source_design']!=digest(ROOT/'design.json') or any(digest(path/n)!=v for n,v in m['files'].items()):
        raise ValueError("Cache failed integrity check")
