"""Six continuous expert designs with explicit conditional direction and raw start weight."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from start_densities import INNER, OUTER, LIMIT, integrate
from direction_height import BOTTOM, color_at, right as rings

HERE = Path(__file__).resolve().parent
SETS = [
    ('shortcut', 'Can purple become a shortcut?', 'The expert uses only plunger position. The two samplers have identical purple and plunger marginals.', ('Four staging zones','Two staging zones')),
    ('preferences', 'Where do strong preferences get demonstrated?', 'The expert has two small regions of strong preference. The same two sampling depressions move between rows.', ('Pockets away from preferences','Pockets on the preferences')),
    ('hidden', 'Can demonstrations resolve a missing region?', 'Both experts follow Soft rings outside the holes. Inside the holes, their central preferences are reversed.', ('Soft rings','Reversed centers')),
]
def radial(x, y):
    return np.hypot((np.abs(x)-.635)/.315, y/LIMIT)

def smoothstep(t):
    u=np.clip(t,0,1)
    return u*u*(3-2*u)

def localized(x,y,orientation):
    return np.exp(-.5*(((np.abs(x)-.635)/.125)**2+((y-orientation*np.sign(x)*.43)/.255)**2))

def fields(case,row,x,y):
    """Evaluate inside the two feasible bands; weights outside those bands are zero."""
    if case=='shortcut':
        p=.5+.4*np.tanh(y/.32)
        along_x=np.exp(-.5*((np.abs(x)-.635)/.155)**2)
        upper=np.exp(-.5*((y-.53)/.245)**2)
        lower=np.exp(-.5*((y+.53)/.245)**2)
        paired=np.where(x>0,upper,lower) if row else .5*(upper+lower)
        w=.06+.94*along_x*paired
    elif case=='preferences':
        p=.5+.43*np.sign(x)*localized(x,y,1)
        w=1-.96*localized(x,y,1 if row else -1)
    elif case=='hidden':
        r=radial(x,y)
        p=rings(x,y)
        w=smoothstep((r-.44)/.22)
        if row:
            flip=1-smoothstep((r-.15)/.25)
            p=p+flip*(1-2*p)
    else:
        raise ValueError(case)
    return np.broadcast_arrays(p,w)

# Match the B4 palette on its positive range. Extend its lowest lightness
# continuously to black for the smooth edges of the zero-weight holes.
def combined(p,w):
    rgb=color_at(p,np.maximum(w,BOTTOM))
    return rgb*np.minimum(1,w/BOTTOM)[...,None]

def gray(w):
    rgb=combined(np.full_like(w,.5),w)
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    lum=linear@np.array([.2126,.7152,.0722])
    g=np.where(lum<=.0031308,12.92*lum,1.055*lum**(1/2.4)-.055)
    return np.repeat(g[...,None],3,axis=-1)

def gap(ax):
    ax.add_patch(Rectangle((-INNER,-LIMIT),2*INNER,2*LIMIT,facecolor='#e3e7eb',edgecolor='#c7cdd1',linewidth=0,hatch='////',zorder=2))

def draw(case,title,note,labels):
    fig=plt.figure(figsize=(12.8,7.0),facecolor='white')
    ink='#23323e'
    fig.text(.034,.944,title,size=21,weight='bold',color=ink)
    fig.text(.035,.892,note,size=10.9,color=ink)
    starts=[.192,.457,.722]; width=.239
    for xx,col in zip(starts,('Right-placement probability','Start weight','Direction and start weight')):
        fig.text(xx,.820,col,fontsize=12.1,weight='bold',color=ink)
    for row,lab in enumerate(labels):
        yy=[.502,.172][row]
        labelwords={'Four staging zones':'Four staging\nzones','Two staging zones':'Two staging\nzones',
                    'Pockets away from preferences':'Pockets\noffset','Pockets on the preferences':'Pockets\naligned',
                    'Soft rings':'Soft rings','Reversed centers':'Reversed\ncenters'}
        fig.text(.034,yy+.145,labelwords[lab],fontsize=12.5,weight='bold',color=ink,va='center')
        axes=[fig.add_axes([left,yy,width,.287]) for left in starts]
        for lo,hi in ((-OUTER,-INNER),(INNER,OUTER)):
            x=lo+(np.arange(210)[None,:]+.5)*(hi-lo)/210
            y=-LIMIT+(np.arange(330)[:,None]+.5)*(2*LIMIT)/330
            p,w=fields(case,row,x,y)
            assert p.min()>=0 and p.max()<=1 and w.min()>=0 and w.max()<=1
            layers=[color_at(p,.5),gray(w),combined(p,w)]
            for ax,rgb in zip(axes,layers):
                ax.imshow(rgb,extent=(lo,hi,-LIMIT,LIMIT),origin='lower',aspect='auto',interpolation='nearest')
        for j,ax in enumerate(axes):
            gap(ax)
            ax.set(xlim=(-OUTER,OUTER),ylim=(-LIMIT,LIMIT),xticks=[-.95,-.32,.32,.95],yticks=[-.93,0,.93])
            ax.tick_params(length=2,labelsize=8,labelleft=j==0,labelbottom=row==1,pad=2,colors=ink)
            if j==0: ax.set_ylabel('Plunger',labelpad=2,fontsize=9)
            if row==1: ax.set_xlabel('Purple position',fontsize=9,labelpad=1)
            for s in ax.spines.values(): s.set_linewidth(.55); s.set_color('#86939a')
    for j in range(2):
        ax=fig.add_axes([starts[j],.059,width,.019])
        t=np.linspace(0,1,500)[None,:]
        # Below 1/32, reserve one tick interval for the linear transition to zero.
        w=np.where(t<1/6,BOTTOM*6*t,2**(6*t-6))
        rgb=color_at(t,.5) if j==0 else gray(w)
        ax.imshow(rgb,extent=(0,1,0,1),aspect='auto')
        ax.set(yticks=[],xticks=[0,.5,1] if j==0 else [0,1/6,.5,5/6,1],
               xticklabels=['All left','50/50','All right'] if j==0 else ['0','1/32','1/8','1/2','1'])
        ax.tick_params(labelsize=8,length=2,pad=2)
        for s in ax.spines.values(): s.set_visible(False)
    fig.text(starts[2],.062,'Hue = direction   ·   Brightness = start weight',fontsize=9,color=ink)
    fig.text(starts[2],.028,'Hatching marks excluded purple positions.',fontsize=8,color='#536371')
    fig.savefig(HERE/f'pair-{case}.png',dpi=160,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)

def audit():
    for case,*_ in SETS:
        for row in (0,1):
            def moment(fn,n=160):
                def integrand(x,y):
                    p,w=fields(case,row,x,y)
                    return w*fn(x,y,p)
                return integrate(integrand,n)
            z=moment(lambda x,y,p:1)
            pr=moment(lambda x,y,p:p)/z
            assert np.isclose(pr,.5)
            print(case,row,'overall right',pr,'P(right | purple positive)',moment(lambda x,y,p:p*(x>0))/moment(lambda x,y,p:x>0))
            if case=='preferences':
                # Independent fine midpoint integration for threshold-defined regions.
                sums=np.zeros(2)
                for s in [-1,1]:
                    x=s*(INNER+(np.arange(900)[:,None]+.5)*(OUTER-INNER)/900)
                    y=-LIMIT+(np.arange(1500)[None,:]+.5)*2*LIMIT/1500
                    p,w=fields(case,row,x,y)
                    sums+=[w.sum(),w[(p>=.80)|(p<=.20)].sum()]
                print('mass on >=80% preference',sums[1]/sums[0])
    v=np.linspace(-LIMIT,LIMIT,751)[None,:]; x=np.linspace(INNER,OUTER,501)[:,None]
    p0,w0=fields('hidden',0,x,v); p1,w1=fields('hidden',1,x,v)
    assert (w0==w1).all() and (p0[w0>0]==p1[w0>0]).all()
    print('Center difference',float(fields('hidden',0,np.array(.635),np.array(0.))[0]-fields('hidden',1,np.array(.635),np.array(0.))[0]))

if __name__=='__main__':
    audit()
    for params in SETS: draw(*params)
