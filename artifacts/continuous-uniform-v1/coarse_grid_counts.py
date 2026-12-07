"""Bin archived starts by the nearest supported 30 × 32 grid position."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from plunger_bc.environment import PURPLE, PLUNGER
from plunger_bc.plots.patterns import DIRECTION, UNDEFINED, GAP, INK, MUTED
from plot_starts import BUDGETS, load_starts

HERE = Path(__file__).resolve().parent
BANDS = np.array_split(np.arange(len(PURPLE)), 2)
RATES = (50,90)

def edges(centers):
    return np.r_[centers[0], (centers[:-1]+centers[1:])/2, centers[-1]]

def collect_counts():
    records=json.loads((HERE/'verification.json').read_text())['datasets']
    checks={(round(100*r['probability_right']),r['episodes']):r for r in records}
    counts={}
    for rate in RATES:
        positions,sides=load_starts(rate)
        # Midpoints separate neighboring cells; the two purple bands are disjoint.
        for n in BUDGETS:
            c=np.zeros((2,len(PURPLE),len(PLUNGER)),dtype=np.int64)
            for side in (0,1):
                p=positions[:n][sides[:n]==side]
                for ix in BANDS:
                    bins=(edges(PURPLE[ix]),edges(PLUNGER))
                    h,_,_=np.histogram2d(p[:,0],p[:,1],bins=bins)
                    c[side,ix,:]=h.astype('int64')
            row=checks[rate,n]
            assert tuple(c.sum(axis=(1,2)))==(row['left'],row['right']) and c.sum()==n
            if rate==90:
                np.testing.assert_array_equal(c.sum(0),counts[50,n].sum(0))
            counts[rate,n]=c
    return counts

def write_cells(counts):
    with (HERE/'coarse-grid-cell-counts.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['target_right','budget','purple_grid','plunger_grid','purple_min','purple_max','plunger_min','plunger_max','left','right','total','right_fraction'])
        ys=edges(PLUNGER)
        for (rate,n), c in counts.items():
            for ix in BANDS:
                xs=edges(PURPLE[ix])
                for k,i in enumerate(ix):
                    for j,y in enumerate(PLUNGER):
                        left,right=map(int,c[:,i,j]);total=left+right
                        writer.writerow([rate/100,n,PURPLE[i],y,*np.round(xs[k:k+2],7),*np.round(ys[j:j+2],7),left,right,total,right/total if total else ''])

def panel(ax,field,cmap,norm,row,col,rows):
    ax.set_facecolor(GAP)
    for ix in BANDS:
        ax.pcolormesh(edges(PURPLE[ix]),edges(PLUNGER),field[ix].T,shading='flat',cmap=cmap,norm=norm,rasterized=True)
    ax.set(xlim=(-.95,.95),ylim=(-.93,.93),xticks=[-.95,-.32,.32,.95],yticks=[-.93,0,.93])
    ax.tick_params(length=2,labelsize=8,color=MUTED,labelleft=col==0,labelbottom=row==rows-1)
    if row==rows-1: ax.set_xlabel('Purple position',fontsize=9,color=INK)
    if col==0: ax.set_ylabel('Plunger position',fontsize=9,color=INK)
    for spine in ax.spines.values(): spine.set_color('#8d98a0');spine.set_linewidth(.55)

def heading(fig, title, note):
    fig.text(.035,.948,title,color=INK,fontsize=20,weight='bold')
    fig.text(.035,.900,note,color=MUTED,fontsize=11)

def share_plot(counts):
    fig,axs=plt.subplots(2,4,figsize=(12.7,6.9))
    fig.subplots_adjust(left=.16,right=.982,bottom=.185,top=.78,wspace=.15,hspace=.22)
    heading(fig,'Observed direction on the original grid','Each cell shows right placements divided by all demonstrations starting in that cell.')
    for i,rate in enumerate(RATES):
        fig.text(.032,axs[i,0].get_position().y0+.12,f'{rate}% right\ntarget',color=INK,fontsize=13,weight='bold',va='center')
        for j,n in enumerate(BUDGETS):
            left,right=counts[rate,n];total=left+right
            field=np.divide(right,total,out=np.full(total.shape,np.nan),where=total>0)
            panel(axs[i,j],field,DIRECTION,Normalize(0,1),i,j,2)
            if i==0: axs[i,j].set_title(f'{n:,} starts',fontsize=12,color=INK,weight='bold',pad=8)
    cb=fig.colorbar(plt.cm.ScalarMappable(Normalize(0,1),DIRECTION),cax=fig.add_axes([.16,.061,.40,.019]),
                    orientation='horizontal',ticks=[0,.5,1])
    cb.ax.set_xticklabels(['All left','50/50','All right']);cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,labelsize=9)
    fig.legend(handles=[Patch(facecolor=UNDEFINED,label='Empty cell'),Patch(facecolor=GAP,label='Excluded starts')],
               frameon=False,loc='center right',bbox_to_anchor=(.983,.070),ncol=2,fontsize=10)
    fig.savefig(HERE/'coarse-grid-right-share.png',dpi=205,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)

def count_plot(counts):
    fig,axs=plt.subplots(4,4,figsize=(12.7,10.3))
    fig.subplots_adjust(left=.16,right=.982,bottom=.103,top=.825,wspace=.15,hspace=.20)
    heading(fig,'Number of trajectories from each cell','White means zero. Red and blue darken linearly with count. All four panels in a column use the same count scale.')
    cmaps=[LinearSegmentedColormap.from_list('left',['white','#224d87']),LinearSegmentedColormap.from_list('right',['white','#9f2c2a'])]
    for j,n in enumerate(BUDGETS):
        peak=max(counts[rate,n].max() for rate in RATES)
        norm=Normalize(0,peak)
        for row,(rate,side) in enumerate((r,s) for r in RATES for s in (0,1)):
            panel(axs[row,j],counts[rate,n][side],cmaps[side],norm,row,j,4)
            if row==0: axs[row,j].set_title(f'{n:,} starts\n0–{peak:,} per cell',fontsize=11,color=INK,weight='bold',pad=8)
            if j==0:
                fig.text(.032,axs[row,0].get_position().y0+.078,f'{rate}% right\ntarget\n'+('Right count' if side else 'Left count'),
                         color=INK,fontsize=11,weight='semibold',va='center')
    fig.text(.16,.022,'Outer cells stop at the feasible boundaries and cover less area than interior cells.',color=MUTED,fontsize=10)
    fig.savefig(HERE/'coarse-grid-side-counts.png',dpi=180,bbox_inches='tight',pad_inches=.20)
    plt.close(fig)

if __name__=='__main__':
    counts=collect_counts()
    write_cells(counts);share_plot(counts);count_plot(counts)
    for (rate,n),c in counts.items():
        print(rate,n,'empty',np.sum(c.sum(0)==0),'both',np.sum(np.all(c>0,axis=0)),'no left',np.sum(c[0]==0))
