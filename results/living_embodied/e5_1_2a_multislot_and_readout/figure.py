import os
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path('.mpl').resolve())
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import json,numpy as np
s=json.load(open('results/summary.json'))
g={(x['arm'],x['test']):x for x in s['groups']}
curves={(x['arm'],x['test'],x['seconds']):x for x in s['curves']}
ink='#172c40';sub='#455e70';muted='#78909f';blue='#4264b2';jade='#05836c';orange='#c65e2b';violet='#7055a3'
mpl.rcParams.update({'font.size':10,'axes.labelcolor':sub,'text.color':ink,'xtick.color':sub,'ytick.color':sub,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bacad3',
                     'axes.titlesize':12,'axes.titleweight':'semibold','axes.titlelocation':'left','font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(16.8,11.6),facecolor='#f0f4f7')
def write(x,y,s,size=10,c=sub,**kw):fig.text(x,y,s,fontsize=size,color=c,**kw)
write(.037,.951,'E5.1   /   Sensor-driven memory and local readout',23,ink,weight='bold')
write(.037,.92,'Paired physical rollouts    •    E3 and memory controls  n = 32    /    Matched refinement  n = 24 per run × 2    /    Vertical ticks mark the two run estimates',12)
def card(x,y,letter,title,desc):
 fig.add_artist(FancyBboxPatch((x,y),.459,.401,boxstyle='round,pad=0.006,rounding_size=0.011',facecolor='white',edgecolor='#dce6eb',zorder=-5))
 write(x+.013,y+.361,letter,16,jade,weight='bold')
 write(x+.038,y+.361,title,15,ink,weight='bold')
 write(x+.013,y+.333,desc,10)
def ax(x,y,w,h,axis='y'):
 a=fig.add_axes([x,y,w,h]);a.set_axisbelow(True);a.grid(axis=axis,color='#e2eaee',lw=.85);a.tick_params(length=0,pad=5);return a
card(.032,.488,'A','Returning to A after learning B','Pure speed (mm/s)   •   All lives, including falls. The last A starts before any relearning.')
a=ax(.071,.583,.245,.192)
x=np.arange(3);width=.245
for i,(arm,col,label) in enumerate([('E3',muted,'E3'),('Single',violet,'One slot'),('Memory',jade,'Four slots')]):
 y=[g[arm,'aba'][k] for k in ['A1_P','B_P','A2_P']]
 b=a.bar(x+(i-1)*width,y,width-.025,color=col,label=label)
 a.bar_label(b,fmt='%.1f',fontsize=9,padding=2)
a.set_xticks(x,['A1','B','A2']);a.set_ylim(0,91)
a.legend(frameon=False,ncols=3,loc='upper center',bbox_to_anchor=(.5,-.14),fontsize=9)
m=g['Memory','aba']
write(.34,.751,'Four-slot routing',11,ink,weight='bold')
for i,(k,label) in enumerate([('separate','A and B separated'),('joint','Also retrieved A'),('first_joint','A on first activity')]):
 y=.709-i*.052
 write(.34,y,label,9.5);write(.472,y,f"{m[k]}/32",10,jade,ha='right',weight='bold')
write(.34,.545,'Joint = distinct A/B modes\nand return to the A mode.',9.5)
card(.51,.488,'B','Last activity after repair','Worst upright life (ms)   •   Log scale, plotted at 10 ms for zero. The dashed line marks 200 ms.')
a=ax(.558,.59,.389,.188)
series=[(['E3'],muted,'E3'),(['Memory'],jade,'Four slots'),(['J18r1','J18r2'],blue,'Ref-J18'),(['J20r1','J20r2'],orange,'2A-J20')]
tasks=['front','rear','gain','crawler'];labs=['Front','Rear','Gain','Crawler6']
a.set_yscale('log');a.axhline(200,color='#bf4533',ls='--',lw=1.35)
x=np.arange(5)
allmax=0
for i,(arms,color,label) in enumerate(series):
 vals=[max(g[b,t][k+'_max'] for b in arms) for t,k in [('aba','repair1'),('aba','repair2'),('front','repair1'),('rear','repair1'),('gain','repair1')]]
 allmax=max(allmax,max(vals))
 a.scatter(x+(i-1.5)*.13,np.maximum(10,vals),s=60,color=color,label=label,edgecolor='white',lw=.6,zorder=4)
 for xx,y in zip(x+(i-1.5)*.13,vals):
  if y>200:a.annotate(f'{y}',(xx,y),xytext=(0,9 if i%2 else -14),textcoords='offset points',ha='center',fontsize=8,color=color)
a.set_ylim(7,allmax*2.2);ticks=[10,50,100,200,500,1000,3000,10000,30000]
ticks=[t for t in ticks if t<allmax*2]
a.set_yticks(ticks,['0' if t==10 else str(t) for t in ticks]);a.minorticks_off()
a.set_xticks(x,['After A1','After B','Front','Rear','Gain']);a.set_xlim(-.42,4.45)
a.legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False,ncol=4,fontsize=9)
card(.032,.05,'C','Reliability and rear-knee learning','Success (%)   •   Mean of two runs. Stable T requires two consecutive successful probes.')
a=ax(.067,.154,.207,.182);b=ax(.316,.154,.149,.182)
x=np.arange(4)
for i,(arms,color,label) in enumerate(series[2:]):
 y=np.array([[g[arm,t]['success']*100/24 for t in tasks] for arm in arms])
 xpos=x+(i-.5)*.36
 a.bar(xpos,y.mean(0),.32,color=color,label=label)
 a.plot(xpos,y.T,'|',mec=ink,ms=8,mew=1.1,ls='none')
 pts=[30,60,90,150,210]
 yr=np.array([[curves[arm,'rear',t]['success']*100/24 for t in pts] for arm in arms])
 b.plot(pts,yr.mean(0),color=color,lw=2,marker='o',ms=5)
 stable=sum(g[arm,'rear']['stable'] for arm in arms)/2
 write(.068+i*.205,.083,f'{label}   T ≤ 150 s    {stable:g} / 24',10,color,weight='bold')
for p in (a,b):
 p.set_ylim(0,102);p.set_yticks([0,25,50,75,100]);p.axhline(62.5,color=muted,lw=1,ls=':')
a.set_xticks(x,labs,fontsize=9);a.set_title('Final probe',pad=10);b.set_title('Rear knee',pad=10)
b.set_xticks(pts,fontsize=9,labels=[str(v) for v in pts]);b.set_xlabel('Experience (s)',labelpad=4)
card(.51,.05,'D','Readout contribution and latency','P − Z (mm/s)   •   P and Z share the same initial state. Latency covers action and update.')
a=ax(.569,.151,.211,.189,'x');b=ax(.838,.151,.11,.189,'x')
a.axvline(0,lw=1,color=sub);b.axvline(.2,lw=1.3,ls='--',color='#bf4533')
for i,(arms,color,label) in enumerate(series):
 y=np.arange(5)[::-1]+(.24-.16*i)
 xx=np.array([[g[arm,t]['PZ'] for t in ['aba']+tasks] for arm in arms])
 a.scatter(xx.mean(0),y,color=color,s=32,edgecolor='white',lw=.5,zorder=3)
 if i>1:a.scatter(xx.flatten(),np.tile(y,2),marker='|',s=37,color=color,lw=1.)
 v=max(g[arm,t]['p99'] for arm in arms for t in ['aba']+tasks)
 b.barh(3-i,v,.45,color=color);b.text(v+.005,3-i,f'{v:.3f}',va='center',fontsize=9)
a.set_yticks(range(5),(['A2']+labs)[::-1]);a.set_xlabel('Mean paired difference',labelpad=6)
b.set_yticks(range(4),['J20','J18','Four','E3']);b.set_xlim(0,.235);b.set_xticks([0,.1,.2]);b.set_xlabel('Max life p99 (ms)',labelpad=6)
write(.037,.018,'Success requires upright mother and probe, ≥ 40 mm/s and ≥ 1 capture.   •   J18 and J20 use identical memory rules.   •   Safety including falls is tabulated separately.',10)
fig.savefig('figures/e5_1_2a_multislot_and_readout.png',dpi=190)
