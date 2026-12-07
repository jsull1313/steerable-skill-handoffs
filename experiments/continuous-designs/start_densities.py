"""Continuous candidate reset densities. Inputs are purple and plunger center coordinates."""
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
INNER, OUTER, LIMIT = .320, .950, .930
AREA = 2 * (OUTER-INNER) * (2*LIMIT)
CASES = [
    ('uniform', 'Uniform', 'Every equal-area region is equally likely.'),
    ('band', 'Band imbalance', '80% of starts have purple on the right.'),
    ('center', 'Plunger near center', 'Purple is uniform. Plunger favors zero.'),
    ('coupled', 'Coupled coordinates', 'Each axis is uniform on its own.'),
    ('zones', 'Two staging zones', 'One cluster in each band, plus a uniform background.'),
    ('pocket', 'Rare pocket', 'One neighborhood is seldom visited.'),
]

def shape(case, x, y):
    if case == 'uniform':
        return np.ones(np.broadcast_shapes(np.shape(x), np.shape(y)))
    if case == 'band':
        return np.where(x>0, 1.6, .4) + 0*y
    if case == 'center':
        return .12 + np.exp(-.5*(y/.29)**2) + 0*x
    if case == 'coupled':
        return 1 + .90*(x/OUTER)*(y/LIMIT)
    if case == 'zones':
        return .13 + np.exp(-.5*(((x-.65*np.sign(x))/.165)**2 +
                                 ((y-.40*np.sign(x))/.31)**2))
    if case == 'pocket':
        return 1 - .96*np.exp(-.5*(((x-.63)/.15)**2 + ((y+.20)/.29)**2))
    raise KeyError(case)

def integrate(fn, n):
    z, w = leggauss(n)
    y = LIMIT*z[None,:]
    width = OUTER-INNER
    total = 0.
    for a in (-OUTER, INNER):
        x = (a + (1+z)*width/2)[:,None]
        total += np.sum(w[:,None]*w[None,:]*fn(x,y))*width/2*LIMIT
    return total

@lru_cache
def normalizer(case):
    return integrate(lambda x,y: shape(case,x,y),64)

def density(case, purple, plunger):
    x, y = np.broadcast_arrays(purple, plunger)
    valid = (abs(x)>=INNER) & (abs(x)<=OUTER) & (abs(y)<=LIMIT)
    return np.where(valid, shape(case,x,y)/normalizer(case), 0.)

def render():
    fig, axes = plt.subplots(2,3,figsize=(12.1,9.8))
    fig.subplots_adjust(left=.080,right=.976,bottom=.136,top=.82,wspace=.20,hspace=.52)
    ink='#203443'
    fig.text(.080,.946,'Where expert trajectories could start',fontsize=23,weight='bold',color=ink)
    fig.text(.081,.905,'Start density relative to uniform. A region at 2× receives twice as many starts as an equal-area region under uniform sampling.',fontsize=10.5,color='#435767')
    cbax=fig.add_axes([.081,.071,.50,.018])
    cmap=LinearSegmentedColormap.from_list('start_density',[(0,'#983f28'),(.10,'#db9871'),(.25,'#f5f0dd'),(.40,'#acd8d0'),(.60,'#43999f'),(.80,'#166b82'),(1,'#183d64')],N=1024)
    norm=Normalize(0,4)
    gap='#d9dce0'
    for (case,title,subtitle), ax in zip(CASES,axes.flat,strict=True):
        integral=integrate(lambda x,y: density(case,x,y),91)
        assert abs(integral-1)<1e-10
        ax.set_facecolor(gap)
        for a,b in [(-OUTER,-INNER),(INNER,OUTER)]:
            # Sample at pixel centers so heatmap boundaries agree with the domain exactly.
            x=a+(np.arange(220)+.5)*(b-a)/220
            y=-LIMIT+(np.arange(420)+.5)*2*LIMIT/420
            values=AREA*density(case,x[None,:],y[:,None])
            assert values.min()>0 and values.max()<=4
            ax.imshow(values,extent=(a,b,-LIMIT,LIMIT),origin='lower',aspect='auto',cmap=cmap,norm=norm,interpolation='nearest')
        ax.set_title(title,loc='left',weight='bold',fontsize=13,color=ink,pad=21)
        ax.text(0,1.028,subtitle,transform=ax.transAxes,fontsize=8.6,color='#435767')
        ax.set(xlim=(-OUTER,OUTER),ylim=(-LIMIT,LIMIT),xticks=[-.95,-.32,.32,.95],yticks=[-.93,0,.93])
        for spine in ax.spines.values(): spine.set(color='#89969c',linewidth=.55)
        ax.tick_params(labelsize=8.5,colors='#4b5d67',length=3,width=.6)
    for ax in axes[:,0]: ax.set_ylabel('Plunger position',fontsize=10,color=ink)
    for ax in axes[-1]: ax.set_xlabel('Purple position',fontsize=10,color=ink)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cbax,orientation='horizontal',ticks=[0,.5,1,2,3,4])
    cb.ax.set_xticklabels(['0×','0.5×','1× · uniform','2×','3×','4×'])
    cb.ax.tick_params(length=2.5,labelsize=9,color=ink)
    cb.outline.set_visible(False)
    fig.legend(handles=[Patch(facecolor=gap,label='Excluded purple positions')],loc='center left',bbox_to_anchor=(.69,.078),frameon=False,fontsize=10)
    fig.savefig(HERE/'continuous-start-density-heatmaps.png',dpi=180,bbox_inches='tight',pad_inches=.24)
    plt.close(fig)

if __name__=='__main__':
    render()
