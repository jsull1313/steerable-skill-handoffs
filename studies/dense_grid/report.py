"""Verify trial-level results, then render side-choice and success maps for the full sweep."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from design import ROOT, NAMES, WIDTHS, STEPS, REPEATS, X, Y, digest, atomic, read, record, quotas
from learning import fitdir
from measure import evaldir
from plunger_bc.evaluation import scene_metrics


def scene_map(ax, field, palette):
    for band in (slice(0, len(X)//2), slice(len(X)//2, None)):
        xs = X[band]
        dx, dy = xs[1]-xs[0], Y[1]-Y[0]
        ax.imshow(field[band].T, origin="lower", interpolation="nearest", cmap=palette,
                  vmin=0, vmax=1, aspect="auto",
                  extent=(xs[0]-dx/2, xs[-1]+dx/2, Y[0]-dy/2, Y[-1]+dy/2))
    ax.set_facecolor("#e9e9e9")
    ax.set_xlim(-1, 1)
    ax.set_xticks([-.9, 0, .9], labels=["−.9", "0", ".9"], fontsize=6)
    ax.set_yticks([-.9, 0, .9], labels=["−.9", "0", ".9"], fontsize=6)
    ax.tick_params(length=2, pad=1)


def verified_maps(name, width, step, target):
    base = evaldir(name, width)
    checkpoint = fitdir(name,width) / f"u{step}.pt"
    path = base / f"u{step}.npz"
    r = read(path.with_suffix(".json"))
    sha = read(checkpoint.with_suffix(".json"))["sha256"]
    if r["weights"] != sha or digest(checkpoint) != sha or digest(path) != r["data"]:
        raise ValueError(f"Failed checksum at {name}, width {width}, update {step}")
    with np.load(path) as z:
        raw = z["outcomes"]
        np.testing.assert_array_equal(z["target_right"],target)
        np.testing.assert_array_equal(z["purple"],X)
        np.testing.assert_array_equal(z["plunger"],Y)
    if raw.shape != (*target.shape,REPEATS) or not np.isin(raw,[-1,0,1]).all():
        raise ValueError(f"Invalid trial data in {path}")
    counts = [(raw==k).sum() for k in (0,1,-1)]
    assert counts == [r[key] for key in ("left","right","failed")]
    assert raw.size == r["trials"]
    metrics = scene_metrics(raw,target)
    for key,value in metrics.items():
        assert value == r[key]
    good = (raw>=0).sum(-1)
    fr = np.full(target.shape, np.nan)
    np.divide((raw==1).sum(-1), good, out=fr, where=good>0)
    return r, fr, good/REPEATS


def plot_block(name,target,steps,data,dest):
    cols = len(steps)+1
    fig,axes=plt.subplots(2*len(WIDTHS),cols,figsize=(15,16),sharex=True,sharey=True)
    side=plt.get_cmap("RdBu_r").copy()
    side.set_bad("#353535")
    success=plt.get_cmap("viridis")
    for j,label in enumerate(["Expert",*[f"{u:,}" for u in steps]]):
        axes[0,j].set_title(label,fontsize=9)
    for i,w in enumerate(WIDTHS):
        for k,(label,cmap) in enumerate([("Right | success",side),("Success",success)]):
            a=axes[2*i+k]
            a[0].set_ylabel(f"width {w:,}\n{label}",fontsize=8)
            scene_map(a[0],target if k==0 else np.ones_like(target),cmap)
            for j,u in enumerate(steps):scene_map(a[j+1],data[w,u][k],cmap)
    fig.suptitle(name.replace("-"," ").title()+"   •   Expert and diffusion-policy outcomes",fontsize=17,y=.985)
    fig.subplots_adjust(top=.945,bottom=.092,left=.082,right=.985,hspace=.15,wspace=.09)
    fig.text(.5,.071,"Purple starting x (horizontal)  ·  Plunger starting x (vertical)  ·  32 rollouts per cell",ha="center",fontsize=10)
    for x0,cmap,label in [(.12,side,"Right among successful rollouts"),(.57,success,"Fraction of successful rollouts")]:
        ax=fig.add_axes([x0,.041,.29,.009])
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=cmap),cax=ax,orientation="horizontal",ticks=[0,.5,1],label=label)
    fig.text(.5,.003,"Light gray = excluded purple positions. Charcoal on a side-choice map = zero successful rollouts.",ha="center",fontsize=8)
    atomic(dest,lambda f:fig.savefig(f,format="png",dpi=150))
    plt.close(fig)


def main():
    records=[]
    dest=ROOT/"results"
    manifest={}
    for i,name in enumerate(NAMES):
        target=quotas()[i].reshape(len(X),len(Y))/1000
        for start in range(0,len(STEPS),6):
            steps=STEPS[start:start+6]
            data={}
            for w in WIDTHS:
                for step in steps:
                    row,side,success=verified_maps(name,w,step,target)
                    data[w,step]=side,success
                    records.append(row)
            path=dest/name/f"maps-{steps[0]}-{steps[-1]}.png"
            plot_block(name,target,steps,data,path)
            manifest[str(path.relative_to(dest))]=digest(path)
    total=sum(row["trials"] for row in records)
    assert len(records)==3000 and total==368640000
    keys=list(records[0])
    import io
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=keys)
    writer.writeheader()
    writer.writerows(records)
    atomic(dest/"checkpoints.csv",lambda f:f.write(buf.getvalue().encode()))
    manifest["checkpoints.csv"]=digest(dest/"checkpoints.csv")
    record(dest/"complete.json",dict(checkpoints=len(records),rollouts=total,files=manifest))
    print(f"Verified {len(records):,} checkpoints and {total:,} complete rollouts.",flush=True)


if __name__=="__main__":
    main()
