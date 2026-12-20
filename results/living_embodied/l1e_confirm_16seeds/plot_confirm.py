from common import np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from stats import arms,seeds,pd

df=pd.read_csv('results/per_seed.csv')
tests=pd.read_csv('results/contrasts.csv')
colors=['#007766','#4656AE','#D57A19','#697785']
ink='#182C3C'
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#ACBBC3',
                     'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold'})
fig=plt.figure(figsize=(15,10),layout='constrained')
g=fig.add_gridspec(3,2,height_ratios=[.12,1,1.25],hspace=.07,wspace=.05)
head=fig.add_subplot(g[0,:])
head.axis('off')
head.text(0,.45,'L1e   /   Held-out replication     •     16 paired seeds',fontsize=17,weight='bold')
head.legend([Line2D([],[],color=c,lw=3) for c in colors],arms,loc='center right',ncol=4,frameon=False)
a,b,c=[fig.add_subplot(g[i,j]) for i,j in [(1,0),(1,1),(2,0)]]
def title(ax,label):
    ax.set_title(label,loc='left',pad=13)
    ax.set_axisbelow(True)
    ax.grid(alpha=.22)
title(a,'a    Continuous lifetime   /   5 s means')
title(b,'b    Injury interval   /   10 s means ± SEM')
for l,r,name,color in [(0,30,'Start','#E3F4F1'),(30,60,'Noise','#FFF1DC'),(60,300,'Front knees disabled','#EFF2F7'),(300,330,'Return','#E3F4F1')]:
    a.axvspan(l,r,color=color,zorder=-2)
    a.text((l+r)/2,600,name,ha='center',fontsize=9)
for k in reversed(range(4)):
    curves=[]
    for s in seeds:
        with np.load(f'raw/{s}_{k+1}.npz') as f:
            curves.append(f['log'][:,0]*1000)
    V=np.array(curves)
    for ax,X,t in [(a,V.reshape(16,-1,250),np.arange(2.5,330,5)),(b,V[:,3000:15000].reshape(16,-1,500),np.arange(65,300,10))]:
        M=X.mean(2)
        y=M.mean(0)
        err=M.std(0,ddof=1)/4
        ax.plot(t,y,color=colors[k],lw=2.2 if k==0 else 1.7,ls=['-','--','-.',':'][k])
        if ax==b:
            ax.fill_between(t,y-err,y+err,color=colors[k],alpha=.11,lw=0)
for ax,start,end in [(a,0,330),(b,60,300)]:
    ax.set(xlim=(start,end),xticks=np.arange(start,end+1,30),xlabel='Lifetime (s)',ylabel='Closure (mm/s)')
    ax.axhline(0,color=ink,alpha=.35,lw=.9)
a.set_ylim(-100,660)
for i,j in [(60,80),(240,300)]:
    b.axvspan(i,j,color=ink,alpha=.045)
title(c,'c    Paired late speed   /   × marks a flip during injury')
for i,s in enumerate(seeds):
    sub=df[df.seed==s]
    c.hlines(i,sub.late_v.min(),sub.late_v.max(),color='#BCCAD2',lw=1.6)
    for k,row in enumerate(sub.itertuples()):
        c.scatter(row.late_v,i,color=colors[k],s=85 if row.flip else 44,marker='x' if row.flip else 'o',zorder=4)
c.set(yticks=range(16),yticklabels=seeds,ylim=(15.7,-.7),xlabel='Closure, 240–300 s (mm/s)',ylabel='Seed')
c.axvline(0,color=ink,alpha=.4)
sg=g[2,1].subgridspec(2,1,height_ratios=[4,3])
for idx,ids in enumerate([[1,3,5,7],[2,4,6]]):
    ax=fig.add_subplot(sg[idx])
    title(ax,['d    StreamLowD − reference   /   95% CI   ★ dual Holm','      Waypoint captures'][idx])
    ax.axvline(0,color=ink,lw=1)
    labels=[]
    for i,num in enumerate(ids):
        r=tests.iloc[num-1]
        label='Early Stream' if num==7 else r.control
        labels.append(f'{num}   {label}')
        col=colors[0] if r.win else colors[3]
        ax.errorbar(r.delta,i,xerr=r.hi-r.delta,fmt='o',color=col,lw=2,capsize=4)
        ax.text(r.hi+(4 if idx==0 else .32),i,f'{r.delta:+.2f}'+(' ★' if r.win else ''),va='center',color=col)
    ax.set(yticks=range(len(ids)),yticklabels=labels,ylim=(len(ids)-.5,-.5),
           xlim=[(-40,201),(-2,15)][idx],xlabel=['Mean paired difference (mm/s)','Mean paired difference (captures)'][idx])
fig.savefig('figures/l1e_confirm_16seeds.png',dpi=210)
