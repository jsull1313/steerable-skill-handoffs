from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter
HERE=Path(__file__).resolve().parent
def read(name):
    with (HERE/name).open() as fp:
        return np.genfromtxt((line.replace('"','') for line in fp),delimiter=',',names=True)
d=read('evaluated-grid.csv')
fine=np.concatenate([read('surface--1.csv'),read('surface-1.csv')])
nold=d['oldR']+d['oldL']
nnew=d['newR']+d['newL']
pold=d['oldR']/nold
pnew=d['newR']/nnew
oldfit=d['oldFit']
newfit=d['newFit']
test=d['test']==1
assert len(d)==960 and test.sum()==192 and (nnew>1).all() and (nold>1).all()
# Unbiased estimate of Bernoulli outcome variance from the independent fresh sample.
var=pnew*(1-pnew)*nnew/(nnew-1)
noise_old=(var[test]/nold[test]).mean()
noise_new=(var[test]/nnew[test]).mean()
signal=max(0,np.mean((oldfit[test]-pnew[test])**2)-noise_new)
rmse=lambda a:float(np.sqrt(np.mean(a**2)))
m=dict(fresh_success=nnew.sum()/(960*256),fresh_right=d['newR'].sum()/nnew.sum(),
       oldfit_vs_old_rmse=rmse((oldfit-pold)[test]),oldfit_vs_fresh_rmse=rmse((oldfit-pnew)[test]),
       newfit_vs_fresh_rmse=rmse((newfit-pnew)[test]),newfit_vs_expert_rmse=rmse((newfit-d['expert'])[test]),
       old_binomial_noise_rms=np.sqrt(noise_old),fresh_binomial_noise_rms=np.sqrt(noise_new),old_surface_residual_rms=np.sqrt(signal),
       estimated_original_mse_noise_fraction=noise_old/(noise_old+signal),newfit_vs_oldfit_rmse=rmse((newfit-oldfit)[test]),
       old_raw_vs_new_raw_rmse=rmse(pold-pnew),raw_fresh_vs_expert_corrected_rmse=np.sqrt(max(0,np.mean((pnew-d['expert'])**2-var/nnew))))
(HERE/'summary.json').write_text(json.dumps(m,indent=2))
print(json.dumps(m,indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#203547','axes.labelcolor':'#293d4b','axes.titlecolor':'#203547','axes.edgecolor':'#85929a','axes.linewidth':.7,'axes.spines.right':False,'axes.spines.top':False,'xtick.color':'#485867','ytick.color':'#485867'})
cm=LinearSegmentedColormap.from_list('p',['#284e91','#649bc2','#f5f3df','#e8a06b','#9c3228'])
fig, axs=plt.subplots(2,2,figsize=(11.5,8.8))
fig.subplots_adjust(left=.085,right=.972,bottom=.165,top=.846,wspace=.20,hspace=.46)
fig.text(.085,.946,'Soft rings with eight times as many rollouts',fontsize=21,weight='bold')
fig.text(.085,.906,'Final width-384 policy   •   Probability of placing right among successful attempts',fontsize=11)
def map_plot(ax,coords,z,title):
    ax.set_facecolor('#eaebec')
    for side in [-1,1]:
        select=np.sign(coords['x'])==side
        b=coords[select]
        x,y=np.unique(b['x']),np.unique(b['y'])
        dx,dy=(x[1]-x[0])/2,(y[1]-y[0])/2
        mat=z[select][np.lexsort((b['x'],b['y']))].reshape(len(y),len(x))
        im=ax.imshow(mat,extent=(x[0]-dx,x[-1]+dx,y[0]-dy,y[-1]+dy),cmap=cm,vmin=0,vmax=1,aspect='auto',interpolation='nearest',origin='lower')
        im.set_clip_path(plt.Rectangle((x[0],y[0]),np.ptp(x),np.ptp(y),transform=ax.transData))
    ax.set(xticks=[-.95,-.32,.32,.95],yticks=[-.93,0,.93],xlim=(-.95,.95),ylim=(-.93,.93),xlabel='Purple position',ylabel='Plunger position')
    ax.set_title(title,loc='left',fontsize=13,weight='bold',pad=9)
    ax.axvline(.635,ls=(0,(3,3)),color='#344651',lw=1.1)
    ax.text(0,0,'No starts',rotation=90,va='center',ha='center',fontsize=9,color='#6d7880')
map_plot(axs[0,0],d,pold,'Original observations · 32 attempts per start')
map_plot(axs[0,1],d,pnew,'Fresh observations · 256 attempts per start')
map_plot(axs[1,0],fine,fine['newFit'],'Surface fitted to the fresh rollouts')
ax=axs[1,1]; ax.set_title('Slice at purple = +0.635',loc='left',fontsize=13,weight='bold',pad=9)
j=np.isclose(d['x'],.635)
f=fine[np.isclose(fine['x'],.635)]
ax.plot(d['y'][j],d['expert'][j],ls=':',lw=1.8,color='#49555e',label='Expert grid target')
ax.plot(f['y'],f['newFit'],color='#0b6667',lw=3,label='Fit from 256 attempts')
ax.plot(f['y'],f['oldFit'],color='#88497e',ls='--',lw=2.2,label='Original fit from 32')
n=nnew[j]; p=pnew[j]; z=1.95996398454
ctr=(p+z*z/(2*n))/(1+z*z/n)
rad=z/(1+z*z/n)*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
ax.errorbar(d['y'][j],p,yerr=[p-(ctr-rad),ctr+rad-p],fmt='o',color='#285253',mfc='white',ms=3.6,elinewidth=.8,capsize=1.8,label='Fresh observations (95% intervals)',zorder=4)
ax.set(xlim=(-.96,.96),ylim=(0,1),xlabel='Plunger position',ylabel='Probability of placing right',xticks=[-.93,0,.93],yticks=[0,.25,.5,.75,1])
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.grid(axis='y',alpha=.16)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False,ncol=2,fontsize=8.3,columnspacing=1,handlelength=2.3)
bar=fig.colorbar(plt.cm.ScalarMappable(Normalize(0,1),cm),cax=fig.add_axes([.085,.067,.34,.019]),orientation='horizontal',ticks=[0,.25,.5,.75,1],format=PercentFormatter(1,decimals=0))
fig.text(.085,.099,'Probability of placing right',fontsize=10)
bar.outline.set_visible(False)
fig.savefig(HERE/'soft-rings-256.png',dpi=175)
