"""Read back the eight delivered files and verify counts, state pairing and episode integrity."""
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile
import hashlib
import io
import json
import numpy as np
from collect import BUDGETS, RATES, HERE, PROJECT, archive_name
from plunger_bc.environment import UNIT, PURPLE, PLUNGER

def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()

def verify():
    summary=[]
    full={}
    all_scenes={}
    for rate in RATES:
        last=BUDGETS[-1]
        with ZipFile(HERE/archive_name(rate,last)) as bank:
            manifest=json.loads(bank.read('manifest.json'))
            counts=[]
            scenes=[]
            running=0
            for r in manifest['shards']:
                payload=bank.read(r['path'])
                assert hashlib.sha256(payload).hexdigest()==r['sha256']
                with np.load(io.BytesIO(payload)) as a:
                    scene,off,right,obs,actions,start,final=(a[k] for k in ('scene','offsets','right','obs','actions','episode_start','final_obs'))
                    n=len(right)
                    assert r['first']==running and n==r['end']-r['first']
                    running+=n
                    assert scene.shape==(n,2) and start.shape==(n,23) and final.shape==(n,26)
                    assert off.shape==(n+1,) and off[0]==0 and np.all(np.diff(off)>0)
                    assert obs.shape==(off[-1],26) and actions.shape==(off[-1],2)
                    assert np.isfinite(obs).all() and np.isfinite(start).all() and np.isfinite(final).all()
                    assert np.all(abs(actions)<=1.) and np.all(np.isin(right,[0,1]))
                    assert np.all((abs(scene[:,0])>=.32)&(abs(scene[:,0])<=.95)&(abs(scene[:,1])<=.93))
                    np.testing.assert_array_equal(start[:,0],((1+scene[:,1])*UNIT).astype('float32')/2)
                    np.testing.assert_allclose(start[:,5],((1+scene[:,0]-.05)*UNIT).astype('float32')/2,rtol=0,atol=6e-8)
                    first=obs[off[:-1]]
                    assert np.all(first[:,17]==1) and np.all(first[:,19]==1)
                    np.testing.assert_array_equal(first[:,0],start[:,0]*2/np.float32(1.6))
                    assert np.all(final[:,19]==1) and np.all(final[:,9]==0)
                    observed_right=(final[:,1]>=final[:,14]-1e-7)
                    observed_left=(final[:,1]+final[:,3]<=final[:,13]+1e-7)
                    assert np.all(observed_right ^ observed_left)
                    np.testing.assert_array_equal(observed_right,right)
                    assert right.sum()==r['right'] and len(actions)==r['transitions']
                    np.testing.assert_allclose(final[:,17],1-np.diff(off)/200,rtol=0,atol=1e-7)
                    counts.append(right)
                    scenes.append(scene)
            assert running==last
            full[rate]=manifest['shards']
            all_scenes[rate]=np.concatenate(scenes)
            side=np.concatenate(counts)
        for size in BUDGETS:
            path=HERE/archive_name(rate,size)
            with ZipFile(path) as archive:
                m=json.loads(archive.read('manifest.json'))
                expect=[r for r in full[rate] if r['end']<=size]
                assert m['shards']==expect and len(expect)>0 and expect[-1]['end']==size
                assert archive.namelist()==[r['path'] for r in expect]+['manifest.json']
                if size!=last:
                    for r in expect:
                        assert hashlib.sha256(archive.read(r['path'])).hexdigest()==r['sha256']
                nr=int(side[:size].sum())
                assert (m['right'],m['left'],m['successes'],m['episodes'])==(nr,size-nr,size,size)
                summary.append(dict(file=path.name,episodes=size,probability_right=rate/100,
                    right=nr,left=size-nr,achieved_right=nr/size,
                    transitions=m['transitions'],sha256=digest(path),bytes=path.stat().st_size))
    np.testing.assert_array_equal(all_scenes[50],all_scenes[90])
    both=all_scenes[50]
    assert len(np.unique(both,axis=0))==len(both)
    assert not np.any(np.isin(both[:,0],PURPLE)&np.isin(both[:,1],PLUNGER))
    filelist=['src/plunger_bc/environment.py','src/plunger_bc/expert.py','studies/dense_grid/batched.py']
    report=dict(datasets=summary,paired_unique_starts=len(both),unique_episodes=2*len(both),
        unique_transitions=sum(r['transitions'] for r in summary if r['episodes']==len(both)),
        scalar_expert_episodes_matched=sum(r['native_parity_checks'] for s in full.values() for r in s),
        positive_purple_starts=int((both[:,0]>0).sum()),
        generator_sources={name:digest(PROJECT/name) for name in filelist},collector_sha256=digest(HERE/'collect.py'))
    (HERE/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    for row in summary: print(row['file'],row['right'],row['left'],row['transitions'])
    print(report['unique_transitions'],'unique transitions;',report['scalar_expert_episodes_matched'],'scalar parity checks')
if __name__=='__main__':
    verify()
