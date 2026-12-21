import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from study import *
from matplotlib.lines import Line2D
dec=json.loads(Path('results/decision.json').read_text())
arms=dec['arms']
colors=dict(zip(dims,['#26748f','#d57437','#5152a1','#178164','#8c5379']))
labels={'Atau':'Aτ','C_iso':'C iso','Explore-Frozen':'Explore-F','Frozen-Base':'Base'}
name=lambda x:labels.get(x,x)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':'#ccd2db','text.color':'#1b3445','xtick.color':'#415461','ytick.color':'#415461',
 'axes.labelcolor':'#415461','axes.titleweight':'bold','axes.titlesize':12,'axes.titlelocation':'left','axes.titlepad':9})
fig=plt.figure(figsize=(16,15),facecolor='#fafbf9')
fig.subplots_adjust(left=.055,right=.98,bottom=.065,top=.892)
grid=fig.add_gridspec(4,1,height_ratios=[1,.93,1.15,1.14],hspace=.52)
def axes(row,n):
 sub=grid[row].subgridspec(1,n,wspace=.26)
 xs=[fig.add_subplot(sub[j]) for j in range(n)]
 for ax in xs:
  ax.grid(axis='y',linewidth=.65,color='#e0e5e7');ax.set_axisbelow(True)
  ax.tick_params(length=0,pad=5)
  ax.set_facecolor('#fafbf9')
 return xs
fig.text(.055,.96,'E4.1    |    Credit timing & shared update capacity',weight='bold',fontsize=23)
fig.text(.055,.931,'Native MuJoCo 4.2    /    330 s per life    /    3 paired repeats    /    T* = '+name(json.loads(Path('results/timing.json').read_text())['T'])+'    /    Independent confirmation uses training-selected DNA',fontsize=12)
curves=read('results/curve.csv')
top=axes(0,len(arms))
for j,(a,ax) in enumerate(zip(arms,top)):
 for i,ls in enumerate(['-','--',':']):
  x=np.array([float(r['fit']) for r in curves if r['arm']==a and int(r['rep'])==i])
  ax.plot(range(1,33),x,color=colors[a],ls=ls,lw=1.35,alpha=.85)
 ax.set_title(f'{name(a)}   ·   {dims[a]*4} B',color=colors[a]);ax.set_xticks([1,8,16,24,32]);ax.set_xlabel('Generation')
top[0].set_ylabel('Elite F   /   rotating conditions')
lo=min(x.get_ylim()[0] for x in top);hi=max(x.get_ylim()[1] for x in top)
for ax in top:ax.set_ylim(lo,hi)
fig.legend(handles=[Line2D([0],[0],color='#324e61',ls=s,label=f'rep {j}') for j,s in enumerate(['-','--',':'])],loc='upper right',bbox_to_anchor=(.984,.977),frameon=False,ncol=3)
data=read('results/main.csv')
main=axes(1,3);dist=axes(2,3)
names=['Quad8  ·  front','Quad8  ·  mixed','Crawler6  ·  mixed']
for k,(ax,bx) in enumerate(zip(main,dist)):
 ax.set_title(names[k]+'   /   success');bx.set_title(names[k]+'   /   pure speed')
 for j,a in enumerate(arms):
  c=colors[a];v=datafor(data,a,k);y=v[1].mean()
  ax.bar(j,y,width=.63,color=c,alpha=.26)
  ax.scatter(j+np.arange(-1,2)*.14,[datafor(data,a,k,i)[1].mean() for i in range(3)],s=31,color=c,edgecolor='white',linewidth=.5,zorder=4)
  ax.text(j,1.045,f'{v[1].sum()}/72',ha='center',weight='bold',color=c)
  for i in range(3):
   p=datafor(data,a,k,i)[0]
   bx.scatter(j+(i-1)*.2+.065*np.sin(np.arange(24)*7),p,s=10,color=c,alpha=.46,lw=0)
  bx.plot([j-.34,j+.34],[np.median(v[0])]*2,color='#1b3445',lw=2.4)
 for t in [ax,bx]:t.set_xticks(range(len(arms)),list(map(name,arms)))
 ax.set_ylim(0,1.14);ax.yaxis.set_major_formatter(PercentFormatter(1))
 bx.axhline(40,ls='--',lw=.8,color='#a26440')
main[0].set_ylabel('Individual success');dist[0].set_ylabel('Raw mm/s  ·  bar = median')
ax,bx,cx=axes(3,3)
ax.set_title('Upright troughs   /   front');bx.set_title('Weight reset   /   front');cx.set_title('Confirmation   /   successes of 16')
for j,a in enumerate(arms):
 y=datafor(data,a,0)[2].sum()
 ax.bar(j,y,width=.55,color=colors[a]);ax.text(j,y+.12,str(y),ha='center')
 v=np.array([float(r['diff']) for r in read('results/fork.csv') if r['arm']==a])
 bx.scatter(j+.18*np.sin(np.arange(len(v))*7),v,color=colors[a],alpha=.56,s=17)
 bx.plot([j-.3,j+.3],[v.mean()]*2,color='#152b3b',lw=2.3)
ax.set_ylabel('Count / 72');ax.margins(y=.2)
bx.axhline(0,color='#778994',lw=.8);bx.set_ylabel('P − Z  mm/s  ·  bar = mean')
for a in [ax,bx]:a.set_xticks(range(len(arms)),list(map(name,arms)))
confirm=read('results/confirm.csv');an=list(dict.fromkeys(x['arm'] for x in confirm))
M=np.array([[datafor(confirm,a,k)[1].sum() for k in range(3)] for a in an])
cx.grid(False);cx.imshow(M,cmap='GnBu',vmin=0,vmax=16,aspect='auto')
cx.set_xticks(range(3),['Front','Mixed','Crawler']);cx.set_yticks(range(len(an)),list(map(name,an)))
for (i,j),v in np.ndenumerate(M):cx.text(j,i,str(v),ha='center',va='center',color='white' if v>=10 else '#132b3b',weight='bold',fontsize=13)
fig.text(.055,.018,'Success = upright throughout, pure ≥ 40 mm/s and ≥ 1 capture.   Main dots grouped by repeat.   P − Z uses one training representative per arm (n = 24).   L1e unavailable.',fontsize=10)
fig.savefig('figures/e4_1_true_cpp_timing_and_capacity.png',dpi=165)
