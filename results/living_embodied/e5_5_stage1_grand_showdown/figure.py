from pathlib import Path
import numpy as np,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S=json.loads(Path('results/summary.json').read_text())
arms=S['arms']
colors=['#00766a','#d48b23','#3a5a9b','#925b92','#8c98a6','#66bfb2']
ink='#152c43';muted='#4d6174';grid='#d9e3ea'
best=S['selection']['best'][-2:]
labels=['S1 champion / '+best,'E5.1 J18r1','E3','Explore-Frozen','Frozen-Base','S1 repeat / '+arms[-1][-2:]]
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':grid,'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0})
fig,axes=plt.subplots(2,3,figsize=(19,11.6))
fig.subplots_adjust(top=.795,bottom=.12,left=.05,right=.978,wspace=.235,hspace=.44)
def group(i,t):
 return next(x for x in S['groups'] if (x['arm'],x['test'])==(arms[i],t))
def title(ax,label,caption):
 ax.set_title(label,loc='left',fontweight='bold',fontsize=14,pad=29)
 ax.text(0,1.035,caption,transform=ax.transAxes,color=muted,fontsize=10)
 ax.grid(axis='y',color=grid,lw=.8);ax.set_axisbelow(True)
def text(x,y,s,size,c=ink,b=False):
 fig.text(x,y,s,fontsize=size,color=c,fontweight='bold' if b else 'normal')
text(.05,.942,'E5.5    /    Stage 1   •   Blind test of a shared 208-byte learning rule',23,ink,True)
text(.05,.906,'32 paired seeds per arena    /    100 generations per repeat    /    76,800 training lives    /    Selection sealed before transfer',13,muted)
for i,x in enumerate([.05,.232,.395,.485,.66,.802]):
 text(x,.861,'●',15,colors[i]);text(x+.016,.862,labels[i],11,ink,True)
a,b,c,d,e,f=axes.ravel()
tasks=['front','rear','gain','crawler','transfer']
names=['Front','Rear','Gain','Crawler6','Hex12']
title(a,'A    Recall after two repairs','Mean pure speed, mm/s   •   S constrains recall to the last slot')
items=['A1_P','B_P','A2_P','A2_Z','A2_S']
for j,i in enumerate([0,1,2,5]):
 g=group(i,'aba');x=np.arange(5)+.2*(j-1.5);y=[g.get(k,np.nan) for k in items]
 a.bar(x,y,.178,color=colors[i])
 if i==0:
  for xx,yy in zip(x,y):a.annotate(f'{yy:.1f}',(xx,yy),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9,color=colors[i],fontweight='bold')
a.set_xticks(range(5),['A1 P','B P','A2 P','A2 Z','A2 S']);a.axhline(0,color=muted,lw=.7);a.margins(y=.18)
title(b,'B    Reliability across bodies','Successes out of 32   •   dashed line marks 20')
for i in range(6):
 x=np.arange(5)+.138*(i-2.5);y=[group(i,t)['success'] for t in tasks]
 b.bar(x,y,.126,color=colors[i])
 if not i:
  for xx,yy in zip(x,y):b.text(xx,yy-1.8,str(yy),ha='center',color='white',fontsize=8,fontweight='bold',rotation=90)
b.axhline(20,ls='--',color=muted,lw=1)
b.set(xticks=range(5),xticklabels=names,ylim=(0,36),yticks=range(0,33,8))
title(c,'C    Experience efficiency','Probe successes / 32   •   front solid, rear dashed')
for i in [0,2,5]:
 for t,ls,marker in [('front','-','o'),('rear','--','s')]:
  q=[r for r in S['curves'] if r['arm']==arms[i] and r['test']==t and r['subset']=='all']
  c.plot([j['t'] for j in q],[j['passed'] for j in q],ls=ls,marker=marker,color=colors[i],lw=2.2 if i==0 else 1.6,ms=5)
c.set(xticks=[30,60,90,150,210],ylim=(-1,34),yticks=range(0,33,8),xlabel='Exposure before cloning (s)')
c.axhline(20,color=muted,ls=':',lw=1)
title(d,'D    Contribution of stored weights','P − Z, mm/s   •   descriptive paired intervals (±2.04 SE)')
for j,i in enumerate([0,1,2,5]):
 ps=[next(p for p in S['pairs'] if p['arm']==arms[i] and p['test']==t and p['contrast'] in ('A2_P-A2_Z','P-Z')) for t in ['aba']+tasks]
 d.errorbar(np.arange(6)+.19*(j-1.5),[p['mean'] for p in ps],yerr=[p['hi']-p['mean'] for p in ps],fmt='o',color=colors[i],ms=6 if i==0 else 4,capsize=2,lw=1.4)
d.axhline(0,lw=1,color=muted);d.set_xticks(range(6),['A2','Front','Rear','Gain','C6','H12'])
title(e,'E    Latest activity after repair','Full-life upright max, ms   •   diamond includes later falls')
for j,i in enumerate([0,1,2,3,5]):
 y=[]
 for t in ['aba']+tasks:
  q=group(i,t)
  y.append(max(q['repair1_max'] or 0,q.get('repair2_max') or 0) if q['repair1_n'] else np.nan)
 e.scatter(np.arange(6)+.155*(j-2),y,color=colors[i],s=46 if not i else 25,zorder=3)
event=next(x['max_ms'] for x in S['repair_sensitivity'] if x['arm']=='S1' and x['test']=='aba' and x['subset']=='prefix')
e.scatter(-.31,event,marker='D',s=50,facecolor='white',edgecolor=colors[0],zorder=4)
e.annotate('S1   260 ms before later fall',(-.31,event),xytext=(16,32),textcoords='offset points',color=colors[0],arrowprops={'arrowstyle':'-','color':colors[0]},fontsize=9)
e.axhline(200,color='#b64730',ls='--',lw=1.4)
e.set_yscale('symlog',linthresh=200,linscale=1.5)
upper=max(300,e.get_ylim()[1]*1.15);ticks=[x for x in (0,100,200,500,2000,10000,30000) if x<upper]
e.set_yticks(ticks,[f'{x:,}' for x in ticks]);e.set_ylim(-20,upper)
e.set_xticks(range(6),['ABA','Front','Rear','Gain','C6','H12'])
title(f,'F    Latency and repeatability','Worst active-life p99, ms   •   bubble area shows four-arena wins')
for i in [0,1,2,3,5]:
 score=sum(group(i,t)['success'] for t in tasks[:4])
 p=max(group(i,t)['p99'] for t in ['aba']+tasks)
 f.scatter(score,p,color=colors[i],s=65+score*2,zorder=3,edgecolor='white')
 if i in [0,5]:
  f.annotate(f"{labels[i][-2:]}   {score}/128   {p:.3f} ms",(score,p),xytext=(0,17 if not i else -25),textcoords='offset points',ha='center',fontsize=9,fontweight='bold',color='#00655c')
f.axhline(.2,color='#b64730',ls='--',lw=1.4)
f.set(xlabel='Sum of four standard arena successes (out of 128)',xlim=(-6,132),ylim=(-.035,max(.225,f.get_ylim()[1]*1.2)))
text(.05,.042,'All falls count as failures. P uses learned weights with learning and exploration off. Z clears weights only. Frozen-Base has no active ticks. E3 has no slot-overwrite arm.',11,muted)
fig.savefig('figures/e5_5_stage1_grand_showdown.png',dpi=210,facecolor='white')
