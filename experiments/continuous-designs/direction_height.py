"""Display continuous start weights with the original B4 placement-direction palette."""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from start_densities import CASES, INNER, OUTER, LIMIT, shape

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT/'src')]
from studies.imbalanced_bc.masked_distributions import MAX_COUNT, colors, GAP

BOTTOM, TOP = 1/32, 2
def color_at(p, w):
    w = np.asarray(w)
    assert np.all((w == 0) | ((w >= BOTTOM-1e-12) & (w <= TOP+1e-12)))
    fraction = np.log(np.maximum(w, BOTTOM)/BOTTOM)/np.log(TOP/BOTTOM)
    return colors(p, np.where(w==0,0,MAX_COUNT**fraction))

def right(x,y):
    return .5 + np.sign(x)*.4*np.cos(2*np.pi*np.hypot((abs(x)-.635)/.315,y/.93))

def draw():
    fig=plt.figure(figsize=(13.5,6.8),facecolor='white')
    ink='#203340'
    fig.text(.047,.937,'Start weight and placement direction',color=ink,weight='bold',fontsize=21)
    fig.text(.047,.881,'All six maps use the same continuous Soft rings direction surface. Only the start weights change.',color=ink,fontsize=11.5)
    size=2.72
    key=fig.add_axes([.078,.305,size/13.5,size/6.8])
    levels=np.linspace(np.log2(BOTTOM),np.log2(TOP),451)
    key.imshow(color_at(np.linspace(0,1,401)[None,:],2**levels[:,None]),extent=(0,1,levels[0],levels[-1]),origin='lower',aspect='auto')
    key.set_yticks([-5,-4,-3,-2,-1,0,1],['1/32','1/16','1/8','1/4','1/2','1','2'])
    key.set_xticks([0,.5,1],['All left','50/50','All right'])
    key.set_ylabel('Unnormalized start weight',fontsize=10)
    key.set_xlabel('Conditional placement direction',fontsize=10,labelpad=7)
    key.set_title('Color for one starting position',fontsize=12,weight='bold',loc='left',pad=10)
    key.tick_params(length=3,labelsize=9)
    fig.legend(handles=[Patch(color='black',label='Zero weight'),Patch(color=GAP,label='Excluded start')],loc='center left',bbox_to_anchor=(.064,.166),frameon=False,ncol=2,fontsize=9,columnspacing=1.1)
    for i,(case,title,_) in enumerate(CASES):
        r,c=divmod(i,3)
        ax=fig.add_axes([.36+.211*c,.493 if r==0 else .115,.177,.275],facecolor=GAP)
        for a,b in ((-OUTER,-INNER),(INNER,OUTER)):
            x=a+(np.arange(200)[None,:]+.5)*(b-a)/200
            y=-LIMIT+(np.arange(340)[:,None]+.5)*(2*LIMIT)/340
            ax.imshow(color_at(right(x,y),shape(case,x,y)),extent=(a,b,-LIMIT,LIMIT),origin='lower',aspect='auto',interpolation='nearest')
        ax.set(xlim=(-OUTER,OUTER),ylim=(-LIMIT,LIMIT),xticks=[-.95,-.32,.32,.95],yticks=[-.93,0,.93])
        ax.tick_params(labelsize=8,length=2.5,labelleft=c==0,labelbottom=r==1)
        if c==0: ax.set_ylabel('Plunger position',fontsize=9)
        if r==1: ax.set_xlabel('Purple position',fontsize=9)
        ax.set_title(title,fontsize=11.5,loc='left',weight='bold',pad=6)
        for edge in ax.spines.values(): edge.set_linewidth(.5)
    fig.savefig(Path(__file__).with_name('continuous-direction-and-height.png'),dpi=175,bbox_inches='tight',pad_inches=.23)
    plt.close(fig)

if __name__=='__main__':
    draw()
