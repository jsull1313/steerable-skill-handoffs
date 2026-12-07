"""Plot recorded continuous expert resets and terminal sides for all eight datasets."""
from pathlib import Path
from zipfile import ZipFile
import io
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED

HERE = Path(__file__).resolve().parent
BUDGETS = (480, 4_800, 48_000, 480_000)
BANDS = ((-.95,-.32),(.32,.95))
PALETTE = np.array([to_rgba('#285b97'), to_rgba('#b33c39')])
SIZES = (4.5, 1.45, .48, .12)

def load_starts(rate):
    scenes, outcomes = [], []
    with ZipFile(HERE / f'right{rate}-480000.zip') as archive:
        for shard in json.loads(archive.read('manifest.json'))['shards']:
            with np.load(io.BytesIO(archive.read(shard['path']))) as a:
                scenes.append(a['scene'])
                outcomes.append(a['right'])
    return np.concatenate(scenes), np.concatenate(outcomes)

def main():
    summary = json.loads((HERE/'verification.json').read_text())
    right_counts = {(r['probability_right'],r['episodes']):r['right'] for r in summary['datasets']}
    fig, axes = plt.subplots(2,5,figsize=(13.8,7.25))
    fig.subplots_adjust(left=.071,right=.984,top=.765,bottom=.215,wspace=.22,hspace=.38)
    fig.text(.071,.94,'Placement direction across continuous starting states',fontsize=22,color=INK,weight='bold')
    fig.text(.071,.889,'Each dot marks one recorded start and is colored by the expert’s successful placement.',fontsize=12,color=MUTED)
    for j,label in enumerate(('Target distribution',*(f'{n:,} starts' for n in BUDGETS))):
        axes[0,j].set_title(label,fontsize=12,pad=10,weight='bold',color=INK)
    for row,rate in enumerate((50,90)):
        coords, side = load_starts(rate)
        if row==0:
            first_coords=coords
        else:
            np.testing.assert_array_equal(coords,first_coords)
        for j,ax in enumerate(axes[row]):
            ax.set_facecolor('white')
            ax.set(xlim=(-.95,.95),ylim=(-.93,.93),xticks=[-.95,-.32,.32,.95],yticks=[-.93,0,.93])
            ax.set_aspect('equal',adjustable='box')
            ax.axvspan(-.32,.32,color=GAP,linewidth=0)
            ax.tick_params(labelsize=7.7,pad=2,length=2.5,color=MUTED,
                           labelleft=j==0,labelbottom=row==1,bottom=row==1,left=j==0)
            for sp in ax.spines.values():
                sp.set_linewidth(.65); sp.set_color('#919ba3')
            if j==0:
                for lo,hi in BANDS:
                    ax.add_patch(Rectangle((lo,-.93),hi-lo,1.86,facecolor=DIRECTION(rate/100),edgecolor='none'))
                ax.set_ylabel('Plunger position',fontsize=9.5,color=INK)
                below=f'{rate}% right everywhere'
            else:
                n=BUDGETS[j-1]
                nr=int(side[:n].sum())
                assert nr==right_counts[rate/100,n]
                ax.scatter(coords[:n,0],coords[:n,1],s=SIZES[j-1],c=PALETTE[side[:n]],edgecolors='none',clip_on=True)
                below=f'{nr/n:.2%} right'
            ax.text(.5,-(.046 if row==0 else .139),below,transform=ax.transAxes,
                    ha='center',va='top',color=INK if j==0 else MUTED,fontsize=9.5,weight='bold' if j==0 else 'normal')
    fig.text(.529,.127,'Purple position',ha='center',fontsize=10.8,color=INK)
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=DIRECTION),
        cax=fig.add_axes([.071,.062,.295,.021]),orientation='horizontal',ticks=[0,.5,1])
    bar.ax.set_xticklabels(['All left','50/50','All right'])
    bar.ax.tick_params(length=2,labelsize=9,colors=MUTED)
    bar.outline.set_visible(False)
    fig.text(.071,.093,'Target probability',color=INK,fontsize=10)
    handles=[Line2D([],[],marker='o',linestyle='none',markerfacecolor=c,markeredgecolor='none',
                    markersize=8,label=lab) for c,lab in zip(PALETTE,['Left placement','Right placement'])]
    handles.append(Patch(color=GAP,label='Excluded starts'))
    fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.989,.065),frameon=False,ncols=3,fontsize=10.2,columnspacing=1.65,handlelength=1.2)
    fig.savefig(HERE/'targets-and-observed-starts.png',dpi=240,bbox_inches='tight',pad_inches=.21)
    plt.close(fig)

if __name__=='__main__':
    main()
