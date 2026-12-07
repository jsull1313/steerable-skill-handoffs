"""Generate paired continuous-start expert banks with nested, independently readable archives."""
import hashlib
import io
import json
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from plunger_bc.environment import PlungerEnv, Scene, UNIT
from plunger_bc.expert import expert_episode

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'studies/dense_grid'))
from batched import Batch, RW, PW

SEED = 2026120607
BUDGETS = (480, 4800, 48000, 480000)
RATES = (50, 90)
SHARD = 2400

def stream(first, kind, rate=0):
    return np.random.Generator(np.random.PCG64([SEED, first, kind, rate]))

def jobs():
    first = 0
    for budget in BUDGETS:
        while first < budget:
            end = min(budget, (first // SHARD + 1) * SHARD)
            yield first, end
            first = end

def sample(first, end, rate):
    n = end-first
    scenes_rng = stream(first, 0)
    coords = scenes_rng.random((n,2))
    # Equal area on the two disjoint bands, uniform along the plunger axis.
    u = coords[:,0].copy()
    coords[:,0] = np.where(u<.5, -.95 + 1.26*u, .32 + 1.26*(u-.5))
    coords[:,1] = -.93 + 1.86*coords[:,1]
    scenes = [Scene(float(x),float(y)) for x,y in coords]
    right = stream(first, 1, rate).random(n) < rate/100
    random = stream(first, 2, rate).random((n,3))
    side = np.where(right,1.,-1.)
    b = Batch(scenes,1)
    starts = b.raw()/np.float32(2)
    offset = b.purple + PW/2 - UNIT
    near = PlungerEnv.target_width/2 + RW/2 + PlungerEnv.red_target_clearance
    far = np.where(side*offset>0, np.minimum(.34,abs(offset)-RW/2-PW/2), .34)
    assert np.all(far>=near)
    park = UNIT + side*(near+(.12+(.92-.12)*random[:,0])*(far-near))
    grip = UNIT+(-.9+1.8*random[:,1])*(RW/2-PlungerEnv.cup_radius)
    speed = .78+(1.-.78)*random[:,2]
    observations, commands = [], []
    while not b.done.all():
        picking = ~b.hold
        error = np.where(picking,grip-b.x,park-(b.red+RW/2))
        dx = np.clip(error/PlungerEnv.max_dx,-speed,speed).astype('float32')
        overshoot = np.abs(dx.astype('float64')*PlungerEnv.max_dx)>np.abs(error)
        dx[overshoot] = np.nextafter(dx[overshoot],np.float32(0))
        reached = np.abs(error-dx.astype('float64')*PlungerEnv.max_dx)<=1e-8
        idle = b.phase==0
        a = np.column_stack([np.where(idle,dx,0),np.where(idle,np.where(picking==reached,1,-1),np.where(b.op==1,1,-1))]).astype('float32')
        observations.append(b.features())
        commands.append(a)
        b.step(a)
    np.testing.assert_array_equal(b.outcome,right)
    valid = np.arange(len(commands))[None,:] < b.steps[:,None]
    obs = np.stack(observations,axis=1)[valid]
    actions = np.stack(commands,axis=1)[valid]
    offsets = np.r_[0,b.steps.cumsum()].astype('int32')
    terminal = b.features()
    # Independently regenerate both sides with the scalar Gym environment.
    # PCG64 consumes three float64 controller uniforms per episode.
    native_checked = 0
    with PlungerEnv() as env:
        for flag in (False,True):
            candidates=np.flatnonzero(right==flag)
            if len(candidates)==0:
                continue
            i=int(candidates[(first//SHARD)%len(candidates)])
            rng=stream(first,2,rate)
            rng.bit_generator.advance(3*i)
            o,a,s,t = expert_episode(env,scenes[i],2*int(flag)-1,rng)
            sel=slice(offsets[i],offsets[i+1])
            for expected, actual in [(o,obs[sel]),(a,actions[sel]),(s,starts[i]),(t,terminal[i])]:
                np.testing.assert_array_equal(expected,actual)
            native_checked+=1
    buf=io.BytesIO()
    np.savez_compressed(buf,scene=coords,right=b.outcome,episode_start=starts,offsets=offsets,
                        obs=obs,actions=actions,final_obs=terminal)
    payload=buf.getvalue()
    receipt=dict(first=first,end=end,path=f'shards/{first:06d}.npz',
                 transitions=int(offsets[-1]),right=int(right.sum()),native_parity_checks=native_checked,
                 sha256=hashlib.sha256(payload).hexdigest())
    return payload,receipt

def archive_name(rate, size):
    return f'right{rate}-{size}.zip'

def build(rate):
    archives={}
    records=[]
    try:
        for size in BUDGETS:
            archives[size]=ZipFile(HERE/(archive_name(rate,size)+'.partial'),'w',compression=ZIP_STORED)
        with ProcessPoolExecutor(max_workers=3) as pool:
            queue=deque()
            remaining=iter(jobs())
            for _ in range(5):
                pair=next(remaining)
                queue.append(pool.submit(sample,*pair,rate))
            while queue:
                payload,rec=queue.popleft().result()
                records.append(rec)
                for size,out in archives.items():
                    if rec['end']<=size:
                        out.writestr(rec['path'],payload)
                pair=next(remaining,None)
                if pair:
                    queue.append(pool.submit(sample,*pair,rate))
                if rec['end'] in BUDGETS or rec['end']%48000==0:
                    print(f'{rate}% right: {rec["end"]:,} / 480,000',flush=True)
        for size,out in archives.items():
            shards=[r for r in records if r['end']<=size]
            rights=sum(r['right'] for r in shards)
            manifest=dict(format='continuous-plunger-episodes-v1',episodes=size,p_right=rate/100,
                right=rights,left=size-rights,successes=size,transitions=sum(r['transitions'] for r in shards),
                seed=SEED,shards=shards,order='generation order, nested prefixes; paired coordinates across conditions',
                native_parity_checks=sum(r['native_parity_checks'] for r in shards),
                geometry='Uniform area on purple [-.95,-.32] and [.32,.95], plunger [-.93,.93].')
            out.writestr('manifest.json',json.dumps(manifest,indent=2))
            out.close()
            name=archive_name(rate,size)
            os.replace(HERE/(name+'.partial'),HERE/name)
    finally:
        for out in archives.values():
            out.close()

if __name__=='__main__':
    for rate in RATES:
        build(rate)
