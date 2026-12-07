from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED

HERE=Path(__file__).resolve().parent
N=(480,4800,48000,480000)
R=(50,90)
xs=(-.635,.635)
fits={(r,n): np.genfromtxt(HERE/f'surface-{r}-{n}.csv.gz',delimiter=',',names=True) for r in R for n in N}
with (HERE/'scores.csv').open() as f:
    scores={(int(row['rate']),int(row['n'])):float(row['mae_pp']) for row in csv.DictReader(f)}
plt.rcParams.update({'font.size':10,'axes.labelcolor':INK,'text.color':INK,'axes.titlecolor':INK,'axes.edgecolor':'#8c959c','axes.linewidth':.6,'xtick.color':MUTED,'ytick.color':MUTED})
fig,axs=plt.subplots(2,4,figsize=(12.4,6.5))
fig.subplots_adjust(left=.16,right=.983,top=.775,bottom=.165,wspace=.15,hspace=.27)
fig.text(.035,.933,'Fitted probability of placing right',fontsize=21,weight='bold')
fig.text(.035,.876,'Each fit uses one outcome per continuous start. The true probability is constant across each row.',fontsize=11,color=MUTED)
for i,r in enumerate(R):
    fig.text(.031,axs[i,0].get_position().y0+.126,f'{r}% right\ntarget',va='center',weight='bold',fontsize=13)
    for j,n in enumerate(N):
        ax=axs[i,j];d=fits[r,n]
        ax.set_facecolor(GAP)
        for sign in (-1,1):
            b=d[np.sign(d['x'])==sign]; x=np.unique(b['x']);y=np.unique(b['y'])
            vals=b['p'][np.lexsort((b['x'],b['y']))].reshape(len(y),len(x))
            assert vals.shape==(121,61) and np.all((vals>=0)&(vals<=1))
            ax.pcolormesh(x,y,vals,shading='gouraud',cmap=DIRECTION,vmin=0,vmax=1)
        ax.set(xticks=[-.95,-.32,.32,.95],yticks=[-.93,0,.93],xlim=(-.95,.95),ylim=(-.93,.93))
        ax.tick_params(length=2,labelsize=8,labelleft=j==0,labelbottom=i==1)
        if i==0: ax.set_title(f'{n:,} demos',weight='bold',pad=7)
        if i==1: ax.set_xlabel('Purple position',fontsize=9)
        if j==0: ax.set_ylabel('Plunger position',fontsize=9)
cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=DIRECTION),cax=fig.add_axes([.16,.050,.45,.018]),orientation='horizontal',ticks=[0,.5,1])
cb.ax.set_xticklabels(['All left','50/50','All right']);cb.ax.tick_params(length=2,labelsize=9);cb.outline.set_visible(False)
fig.text(.70,.048,'Gray = excluded starts',color=MUTED,fontsize=10)
fig.savefig(HERE/'eight-fitted-surfaces.png',dpi=190,bbox_inches='tight',pad_inches=.2);plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(10.7,7.25))
fig.subplots_adjust(left=.102,right=.973,top=.777,bottom=.177,hspace=.43,wspace=.21)
fig.text(.04,.934,'Direction curves through both purple bands',fontsize=21,weight='bold')
fig.text(.04,.873,'Each curve holds purple fixed and varies the plunger position. The dotted line is the true probability.',fontsize=11,color=MUTED)
colors=['#a8402e','#d28b27','#267f83','#314d82']
for i,r in enumerate(R):
    lines=[]
    for ax,cut in zip(axs[i],xs):
        ax.axhline(r/100,ls=':',c='#202934',lw=1.8,zorder=5,label='True probability')
        for n,color in zip(N,colors):
            d=fits[r,n];b=np.sort(d[np.isclose(d['x'],cut)],order='y')
            assert len(b)==121
            ax.plot(b['y'],b['p'],color=color,lw=2,label=f'{n:,} demos');lines.extend(b['p'])
        ax.set_xlim(-.93,.93);ax.set_xticks([-.93,0,.93])
        ax.grid(axis='y',alpha=.16)
        ax.spines[['right','top']].set_visible(False)
        if i==0: ax.set_title(f'Purple = {cut:+.3f}',fontsize=13,weight='bold',pad=9)
        else: ax.set_xlabel('Plunger position')
    # Shared percentage-point window around the reference within each row.
    lo=np.floor((min(lines)-.009)*20)/20;hi=min(1,np.ceil((max(lines)+.009)*20)/20)
    for ax in axs[i]:
        ax.set_ylim(lo,hi);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_yticks(np.arange(lo,hi+.001,.05));ax.tick_params(labelsize=9)
    axs[i,0].set_ylabel(f'{r}% right target\nEstimated P(right)')
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='center',bbox_to_anchor=(.51,.07),ncol=5,frameon=False,fontsize=10)
fig.savefig(HERE/'eight-fitted-curves.png',dpi=190,bbox_inches='tight',pad_inches=.23)
