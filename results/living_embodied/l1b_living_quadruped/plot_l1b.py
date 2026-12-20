import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,json
from pathlib import Path
from run_l1b import ARMS
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','font.size':10,'axes.labelcolor':'#304257','axes.titleweight':'bold'})
fig=plt.figure(figsize=(15,14),layout='constrained')
grid=fig.add_gridspec(4,3,height_ratios=[1.4,1.15,.85,1.35])
fig.suptitle('L1b   /   Continuous pursuit through hardware change                         10 paired seeds   •   50 lifetimes',fontsize=17,fontweight='bold')
colors=['#007a77','#ca6221','#885395','#336bc1','#707780']
data={a:np.stack([np.load(f'raw/{a}_{s}.npz')['trace'] for s in range(101,111)]) for a in ARMS}
L=data[ARMS[0]]
for j,(name,b) in enumerate(zip(['a    Healthy    0–30 s','Injury    180–240 s','Return    240–270 s'],[L[0,:1500],L[0,9000:12000],L[0,12000:]])):
    ax=fig.add_subplot(grid[0,j])
    ax.plot(*b[:,11:13].T,color=colors[0],lw=1.5)
    ax.scatter(*b[b[:,1]>0,13:15].T,s=32,facecolors='none',edgecolors=colors[1],label='Captured target')
    ax.scatter(*b[0,11:13],s=45,marker='>',c='#1e2c40',label='Start')
    ax.set(aspect='equal',xlabel='x (m)',ylabel='y (m)');ax.set_title(f'{name}   ·   {int(b[:,1].sum())} hits',loc='center',fontsize=10)
    if j==0:ax.legend(fontsize=8,loc='best',title='LivingMind · seed 101')
def timeplot(ax,y,col,title):
    for left,right in [(30,60),(240,270)]:ax.axvspan(left,right,color='#e3ebef',zorder=-2)
    for i,a in enumerate(ARMS if col<3 else ARMS[:1]):
        b=data[a][:,:,col].reshape(10,135,100).mean(2)*y
        ax.plot(np.arange(1,270,2),b.mean(0),label=a,lw=2 if i==0 else 1.3,color=colors[i],alpha=.94,zorder=8-i)
    ax.set(xlim=(0,270),xticks=[0,30,60,120,180,240,270],title=title)
ax=fig.add_subplot(grid[1,:])
timeplot(ax,1,0,'b    Closure (mm/s)    •    2 s means    /    Healthy → noise → injury → return')
ax.set_ylim(bottom=-105);ax.legend(ncol=5,loc='lower center',fontsize=9)
ax=fig.add_subplot(grid[2,0])
timeplot(ax,100,2,'Upright (%)')
ax.set_xlabel('Time (s)')
ax=fig.add_subplot(grid[2,1])
timeplot(ax,100,5,'c    LivingMind (%)')
ax.lines[0].set_label('Assembly 1')
ax.plot(np.arange(1,270,2),L[:,:,8].reshape(10,135,100).mean((0,2))*100,color=colors[1],label='Updates')
ax.legend(fontsize=8);ax.set_xlabel('Time (s)')
ax=fig.add_subplot(grid[2,2])
records=[]
for arm in ARMS[:2]:
    for s,a in enumerate(data[arm],101):
        z=np.flatnonzero(a[12000:,5]==0)
        records.append(dict(arm=arm,seed=s,prior=int(a[11999,5]),snap_ms=int(z[0]*20) if z.size else None,stage3_updates=int(a[3000:12000,8].sum()),duty=a[:1500,8].mean()))
ax.bar(range(101,111),[r['snap_ms'] for r in records[:10]],color=colors[0])
ax.axhline(200,color=colors[1],ls='--')
ax.set(title='Snap-back (ms)',xlabel='LivingMind seed',xticks=range(101,111))
df=pd.read_csv('results/contrasts.csv')
for j,(idx,title) in enumerate([([0,2,4],'d    Closure vs controls (mm/s)'),([6,7,8,9,11],'Closure vs online arms (mm/s)'),([1,3,5,10],'Captures (count)')]):
    ax=fig.add_subplot(grid[3,j])
    ax.axvline(0,color='#929ca5',lw=1)
    for n,i in enumerate(idx):
        r=df.iloc[i]
        ax.errorbar(r.effect,n,xerr=[[r.effect-r.low],[r.high-r.effect]],fmt='o' if r['pass'] else 's',mfc=colors[0] if r['pass'] else 'white',color=colors[0],capsize=4)
    ax.set(yticks=range(len(idx)),yticklabels=[df.rival[i].replace('L1b-','')+'\n'+df.metric[i].replace('_caps','') for i in idx],title=title,ylim=(len(idx)-.4,-.6),xlabel='LivingMind − rival')
fig.supxlabel('Paired mean differences with unadjusted 95% CIs    •    Filled circles pass both Holm-adjusted tests',fontsize=11)
fig.savefig('figures/l1b_living_quadruped.png',dpi=200)
json.dump(dict(switches=records,peak_reserved_bytes=int(pd.read_csv('results/train_curve.csv').reserved_bytes.max()),reflex_p99_ms={a:np.percentile(b[:,:,4],99,axis=1).tolist() for a,b in data.items()}),open('results/latency_memory.json','w'),indent=2)
