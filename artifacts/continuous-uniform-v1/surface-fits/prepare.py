"""Export binary fit inputs from the paired continuous archives."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_starts import load_starts, BUDGETS

out=Path(sys.argv[1])
rng=np.random.default_rng(6317)
test=np.zeros(BUDGETS[-1],dtype='u1')
last=0
for n in BUDGETS:
    test[rng.choice(np.arange(last,n),size=(n-last)//5,replace=False)]=1
    assert test[:n].sum()==n//5
    last=n
test.tofile(out/'test.bin')
for rate in (50,90):
    scene, labels=load_starts(rate)
    labels.astype('u1').tofile(out/f'right{rate}.bin')
    if rate==50:
        scene[:,0].astype('<f8').tofile(out/'x.bin')
        scene[:,1].astype('<f8').tofile(out/'y.bin')
        paired=scene
    else:
        np.testing.assert_array_equal(scene,paired)
