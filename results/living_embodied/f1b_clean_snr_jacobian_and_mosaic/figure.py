import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
data=json.loads(Path('results/summary.json').read_text())
b=data['blind'];dev=data['direction'];F=data['F1']
tests=['rear','crawler','front','gain'];titles=['Rear','Mask 40','Front','Gain']
arms=['VectorJ','VectorJ+Inv','ScalarMatched','ShuffledJ','J18r1','E3','Explore-Frozen','Frozen-Base']
def pick(table,**keys):return next(r for r in table if all(r[k]==v for k,v in keys.items()))
def behavior(t,a):return pick(b['behavior'],test=t,arm=a)
navy='#172d43';teal='#007968';rust='#c14d2c';grey='#8495a4';blue='#315ea0'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':'#d0dbe3','xtick.color':navy,'ytick.color':navy,'axes.titleweight':'bold','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
fig,axs=plt.subplots(2,3,figsize=(16,9.7))
fig.subplots_adjust(left=.06,right=.977,bottom=.102,top=.825,wspace=.43,hspace=.56)
fig.text(.045,.943,'F1b    /    Accurate impulse prediction did not translate into better gait',fontsize=21,weight='bold')
fig.text(.046,.902,'Single-life online learning   •   20 ms impulse, global context, 0.64 logit norm   •   8 development seeds   /   32 blind seeds per task and arm',fontsize=12)
for ax,title in zip(axs.flat,['A    Held-out direction cosine','B    Residual / fitted pulse RMS','C    Blind successes out of 32','D    Rear knees: pure-read success','E    Effect of reading weights','F    Repair tails under active writing']):
 ax.set_title(title,loc='left',fontsize=13,pad=17)
 ax.grid(axis='y',color='#e4eaee')
for ax,k in zip(axs[0,:2],['cos','ratio']):
 series=[]
 for t in tests[:2]:
  orig=pick(F['direction'] if k=='cos' else F['snr'],test=t,H=5)['cosine' if k=='cos' else 'residual_ratio']
  series.append([orig,pick(dev,test=t,H=1,profile=14)[k],pick(b['volume'],test=t)[k]])
 x=np.arange(2)
 for i,(color,name) in enumerate(zip([grey,blue,teal],['F1 dev, H5','F1b dev','F1b blind'])):
  bars=ax.bar(x+.235*(i-1),np.array(series)[:,i],width=.215,color=color,label=name)
  ax.bar_label(bars,fmt='%.3f' if k=='cos' else '%.2f',fontsize=9,padding=3)
 ax.set_xticks(x,titles[:2]);ax.set_ylim(0,.97 if k=='cos' else 10)
 ax.legend(frameon=False,ncol=3,fontsize=8.7,loc='upper center',handlelength=1,columnspacing=1)
 if k=='cos':ax.axhline(.2,ls='--',lw=1,color=rust);ax.text(1.49,.215,'gate',ha='right',color=rust,fontsize=8)
ax=axs[0,2];ax.grid(False)
vals=np.array([[behavior(t,a)['success'] for t in tests] for a in arms])
ax.imshow(vals,aspect='auto',cmap=LinearSegmentedColormap.from_list('m',['#f0f5f6','#93cfc0','#006657']),vmin=0,vmax=28)
ax.set_yticks(range(8),arms,fontsize=9);ax.set_xticks(range(4),titles)
for i,j in np.ndindex(vals.shape):ax.text(j,i,str(vals[i,j]),ha='center',va='center',weight='bold',color='white' if vals[i,j]>=20 else navy)
ax.axhline(3.5,color='white',lw=2);ax.axhline(5.5,color='white',lw=2)
ax=axs[1,0]
for i,col,m in [(4,navy,'s'),(5,grey,'^'),(0,teal,'o'),(1,rust,'D')]:
 r=pick(b['curve'],arm=arms[i]);x=[30,60,90,150,210]
 ax.plot(x,[r['p'+str(u)] for u in x],marker=m,lw=2,color=col,label=arms[i])
ax.set_xticks(x);ax.set_xlabel('Injured experience (s)');ax.set_yticks([0,4,8,12,16]);ax.set_ylim(-.7,21)
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
ax=axs[1,1];ax.grid(False);ax.grid(axis='x',color='#e4eaee')
ax.axvline(0,color=navy,lw=.9,ymax=.85)
for i,col in enumerate([teal,rust]):
 a=arms[i];r=[behavior(t,a) for t in tests];y=np.arange(4)+(i-.5)*.31
 x=np.array([z['PZ'] for z in r])
 ax.errorbar(x,y,xerr=[x-[z['lo'] for z in r],[z['hi'] for z in r]-x],color=col,fmt='o',capsize=3,lw=2,label=a)
ax.set_yticks(range(4),titles);ax.set_ylim(3.6,-1.05)
ax.set_xlabel('P − Z (mm/s), paired 95% t intervals')
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
ax=axs[1,2];ax.axhline(200,color=navy,ls='--',lw=1.1,zorder=0)
for i,col in enumerate([teal,rust]):
 a=arms[i];r=[pick(b['repair'],test=t,arm=a,scope='full') for t in tests]
 bars=ax.bar(np.arange(4)+.34*(i-.5),[v['last_ms'] for v in r],width=.31,label=a,color=col)
 labels=ax.bar_label(bars,labels=[str(v['late_last_ms'])+'/'+str(v['n']) for v in r],fontsize=8.5,padding=4)
 for txt in labels:txt.set_bbox(dict(facecolor='white',edgecolor='none',pad=.3))
ax.set_ylim(0,1580);ax.set_xticks(range(4),titles)
ax.set_ylabel('Worst last active tick (ms)');ax.legend(frameon=False,loc='upper left',fontsize=9)
ax.set_xlabel('Labels show late / upright lives')
fig.text(.046,.035,'A–B   F1 and F1b use different windows, units and probes.     C–F   Blind cohort only.     E   Z retains the inverse reflex when present.     F   Dashed line = 200 ms.',fontsize=10,color='#465b70')
fig.savefig('figures/f1b_clean_snr_jacobian_and_mosaic.png',dpi=220)
fig.savefig('tmp/preview.png',dpi=88)
