"""Compare batched physics against the Gym environment at every decision."""
import numpy as np
from plunger_bc.environment import PlungerEnv
from plunger_bc.expert import expert_episode
from batched import Batch
from design import SCENES

def check():
    rng=np.random.default_rng(783)
    scenes=[SCENES[i] for i in [0,63,1919,1920,3776,3839,*rng.integers(len(SCENES),size=28)]]
    envs=[PlungerEnv() for _ in scenes];b=Batch(scenes,1);plans=[]
    for i,(e,s) in enumerate(zip(envs,scenes,strict=True)):
        _,acts,_,_=expert_episode(e,s,1 if i%2 else -1,rng)
        plans.append(acts)
        e.reset(options={'scene':s})
    np.testing.assert_array_equal(b.raw(),np.stack([e.raw_observation() for e in envs]))
    for tick in range(200):
        actions=rng.uniform(-1,1,(len(scenes),2)).astype('float32')
        for i,e in enumerate(envs):
            if e.info()['episode_done']:continue
            if i%3!=2 and tick<len(plans[i]):actions[i]=plans[i][tick]
            e.step(actions[i])
        b.step(actions)
        np.testing.assert_array_equal(b.features(),np.stack([e.features() for e in envs]))
        np.testing.assert_array_equal(b.done,[e.info()['episode_done'] for e in envs])
        np.testing.assert_array_equal(b.outcome,[(int(e.red_clear_side()=='right') if e.success() else -1) for e in envs])
    print('Gym parity passed for 34 expert and random trajectories including deadline and edge scenes',flush=True)
if __name__=='__main__':check()
