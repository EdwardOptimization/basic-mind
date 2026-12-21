from pathlib import Path
import numpy as np, json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
S=json.loads(Path('results/summary.json').read_text())
arms=list(S['selection']['by_arm'].values())+['E3','WP_r2']
labels=['Bout-Full · '+arms[0][-2:],'Bout-NoRatchet · '+arms[1][-2:],'E3','E5.3 · WP r2']
tones=['#00786e','#c65d24','#345c9e','#8b5695']
ink='#142e42'; muted='#4b6477'; grid='#d7e2e9'
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':grid,'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(16,10),facecolor='white')
def text(x,y,s,size=11,c=ink,bold=False,**kw):
 fig.text(x,y,s,fontsize=size,color=c,fontweight='bold' if bold else 'normal',**kw)
def title(x,y,k,s):
 text(x,y,k,16,'#00786e',True)
 text(x+.027,y,s,15,ink,True)
def get(key,a,**match):
 return next(r for r in S[key] if r['arm']==a and all(r[k]==v for k,v in match.items()))
def panel(box):
 a=fig.add_axes(box);a.set_axisbelow(True);a.grid(axis='y',color=grid,lw=.8)
 a.set_ylim(0,112);a.set_yticks([0,25,50,75,100],['0','25','50','75','100%'])
 return a
text(.048,.943,'E5.4    /    Coherent gait bouts and retention',23,ink,True)
text(.049,.903,'Paired validation   •   24 seeds per task   •   Training-selected genomes   •   Pure readout after 210 s of exposure',12,muted)
for j,(s,c) in enumerate(zip(labels,tones)):
 x=[.05,.26,.53,.68][j]
 text(x,.856,'●',14,c,True);text(x+.019,.856,s,12,c,True)
title(.048,.79,'A','Individual success by task')
ax=panel([.077,.544,.39,.211])
tasks=['front','rear','gain','crawler']
for j,a in enumerate(arms):
 yy=[get('groups',a,test=t)['success'] for t in tasks]
 b=ax.bar(np.arange(4)+(j-1.5)*.20,np.array(yy)/24*100,.18,color=tones[j])
 ax.bar_label(b,labels=list(map(str,yy)),fontsize=10,color=tones[j],padding=3)
ax.set_xticks(range(4),['Front knees','Rear knees','Gain loss','Crawler6'])
text(.077,.482,'Labels show passes out of 24. Falls count as failures.',10,muted)
title(.524,.79,'B','Learning and 150 → 210 s retention')
for i,t in enumerate(tasks[:2]):
 ax=panel([.55+.22*i,.572,.19,.159])
 ax.set_title(['Front knees','Rear knees'][i],fontsize=11,color=muted)
 for j,a in enumerate(arms):
  tt=[30,60,90,150,210]
  r=[get('curves',a,test=t,elapsed=q) for q in tt]
  ax.plot(tt,[v['success']/24*100 for v in r],marker=['o','s','^','D'][j],c=tones[j],lw=2,ms=5,alpha=.94)
  v=r[-1];x=.55+.22*i+j*.048
  text(x,.506,f"{v['held']}/{v['at150']}" if v['at150'] else '—',10,tones[j],True)
  text(x,.482,f"{v['T150']}/24",10,tones[j],True)
 ax.set_xticks(tt,['30','60','90','150','210 s']);ax.set_xlim(22,220)
 if i:ax.set_yticklabels([])
text(.541,.506,'Kept',9,muted,ha='right');text(.541,.482,'T ≤ 150',9,muted,ha='right')
text(.55,.447,'Lines show single-probe passes. T requires two consecutive passes.',9.7,muted)
title(.048,.39,'C','Crawler6 success by damage mask')
ax=panel([.077,.135,.39,.218])
ms=[2,8,10,40,32]
for j,a in enumerate(arms):
 rows=[get('masks',a,mask=m) for m in ms]
 b=ax.bar(np.arange(5)+(j-1.5)*.20,[100*r['success']/r['n'] for r in rows],.18,color=tones[j])
 ax.bar_label(b,labels=[str(r['success']) for r in rows],fontsize=10,color=tones[j],padding=3)
ax.set_xticks(range(5),[f"{m}\nn = {r['n']}" for m,r in zip(ms,rows)])
title(.524,.39,'D','Readout effect and safety')
ax=fig.add_axes([.521,.115,.452,.23]);ax.axis('off')
data=[]
for a in arms:
 r=get('safety',a)
 data.append([get('groups',a,test=t)['PZ'] for t in tasks]+[r['max_ms'],r['timeouts'],1000*r['max99']])
hi=max(1,np.abs(np.array(data)[:,:4]).max())
for j,h in enumerate(['Front','Rear','Gain','Crawl','Last ms','Late','p99 μs']):
 x=.135+.121*j
 ax.text(x+.058,.86,h,ha='center',fontsize=10.5,color=muted)
 for i,row in enumerate(data):
  y=.68-.181*i;v=row[j]
  c=('#00786e' if v>=0 else '#c65d24') if j<4 else ('#b4352b' if v>[200,0,200][j-4] else '#56748b')
  ax.add_patch(Rectangle((x,y-.068),.115,.164,fc=c,alpha=(.055+.27*abs(v)/hi if j<4 else .09)))
  ax.text(x+.057,y+.012,f'{v:+.1f}' if j<4 else f'{v:.1f}' if j==6 else str(v),ha='center',va='center',fontsize=10.5,color=ink)
  if j==0:ax.text(.122,y+.012,['Full','NoRat.','E3','WP'][i],ha='right',va='center',color=tones[i],weight='bold')
ax.text(.374,1,'P − Z   /   mm s⁻¹',ha='center',weight='bold')
ax.text(.797,1,'Repair  •  Latency',ha='center',weight='bold')
text(.54,.097,'Last ms = worst repair delay. Late = repairs > 200 ms out of 72.',10,muted)
text(.54,.072,'p99 = slowest active-life 99th percentile. Budget = 200 μs.',10,muted)
text(.077,.055,'Mask counts reuse the same seeds across controllers.',10,muted)
fig.savefig('figures/e5_4_coherent_bout_evodna.png',dpi=200)
