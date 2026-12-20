import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_l1 import *
from pathlib import Path
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'font.size':10})
colors=['#008376','#d75526','#6562aa','#214761','#92999c']
def development():
    fig,ax=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for i,d in enumerate(['dev1','dev2','dev3']):
        frame=pd.read_csv(f'{d}/results/train_curve.csv')
        for a,key,label in zip(ax.flat,['mm_s','upright','captures','rma_mm_s'],['Closure (mm/s)','Upright fraction','Captures per 30 s','Healthy RMA (mm/s)']):
            a.plot(frame.steps/1000,frame[key],'.-',color=colors[i],label=['TD3','TD3 + regularization','5-step TD3'][i])
            a.set_ylabel(label);a.set_xlabel('Healthy transitions (thousands)')
    for a,v in zip(ax.flat,[100,.95,2]):a.axhline(v,color='#253139',ls='--',lw=1)
    ax[0,0].legend(frameon=False)
    fig.suptitle('Quad8-3D   /   Birth diagnostics   •   Development seeds 1 & 2',fontweight='bold')
    fig.savefig('figures/birth_diagnostics.png',dpi=190)
def formal():
    seeds=locked()['formal']
    fig=plt.figure(figsize=(15,12),layout='constrained')
    grid=fig.add_gridspec(4,6,height_ratios=[1,1,.7,1.2])
    traj=[fig.add_subplot(grid[0,i*2:i*2+2]) for i in range(3)]
    speed,up=[fig.add_subplot(grid[1,i:i+3]) for i in (0,3)]
    duty=fig.add_subplot(grid[2,:4]);lat=fig.add_subplot(grid[2,4:])
    for arm,col in zip(ARMS,colors):
        rows=[]
        for s in seeds:
            with np.load(f'raw/{s}_{arm}.npz') as d:
                r=d['rows'];r[:,2]=r[:,2]>.5
                rows.append(r.reshape(135,100,-1).mean(1))
                if s==101 and arm==ARMS[0]:
                    for a,w in zip(traj,['healthy','late','return']):
                        z=slice(*W[w]);xy=d['poses'][z,:2];goals=d['goals'][z][r[z,1]>0]
                        a.plot(*xy.T,color=col);a.scatter(*goals.T,s=20,color=colors[1])
                        a.axis('equal');a.set_title(f'a   {w} · seed 101 (m)')
        avg=np.mean(rows,axis=0)
        x=np.arange(1,270,2)
        for a,j in [(speed,0),(up,2)]:a.plot(x,avg[:,j],label=arm,color=col,lw=1.4)
        if arm==ARMS[0]:
            duty.plot(x,avg[:,5],label='Assembly 1',color=col)
            duty.plot(x,avg[:,6],label='Update duty',color=colors[1])
    for a,title in zip([speed,up,duty],['b   Closure (mm/s)','Upright fraction','c   LivingMind']):
        for k in (30,60,240):a.axvline(k,color='grey',ls=':',lw=1)
        a.set_title(title);a.set_xlabel('Time (s)')
    speed.legend(frameon=False,fontsize=8);duty.legend(frameon=False)
    times=pd.read_json('results/latency_memory.json')
    lat.bar(seeds,times[times.arm==ARMS[0]].snap_ms,color=colors[0]);lat.set_title('Snap-back (ms) · −1 = failed')
    df=pd.read_csv('results/contrasts.csv')
    for i,m in enumerate(['speed','captures']):
        a=fig.add_subplot(grid[3,i*3:i*3+3]);z=df[df.metric==m];y=np.arange(len(z))
        a.errorbar(z.effect,y,xerr=[z.effect-z.lo,z.hi-z.effect],fmt='o',color=colors[0],capsize=3)
        a.set_yticks(y,z.against+' / '+z.window);a.axvline(0,color='grey')
        a.set_title('d   Paired difference ± 95% CI · '+('mm/s' if not i else 'counts'))
    fig.savefig('figures/l1_living_quadruped.png',dpi=200)
if __name__=='__main__':
    development()
    if Path('frozen.json').exists():formal()
