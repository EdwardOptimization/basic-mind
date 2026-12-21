from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from run import arms
d=json.loads(Path('results/summary.json').read_text())
g={(r['test'],r['arm']):r for r in d['groups']}
p={(r['arm'],r['contrast']):r for r in d['paired'] if r['test']=='aba'}
ink='#152b42';muted='#4d6375';line='#dee6eb'
colors=['#006f81','#c6502d','#8261a5','#667887']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':muted,
                     'axes.edgecolor':line,'axes.spines.top':False,'axes.spines.right':False,
                     'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.titleweight':'bold','axes.titlecolor':ink,'axes.axisbelow':True})
fig=plt.figure(figsize=(16,11.3),facecolor='white')
fig.text(.046,.951,'E5.0    |    Frozen 208-byte DNA under repeated and unseen faults',fontsize=21,weight='bold')
fig.text(.046,.918,'32 paired seeds per condition    /    Native MuJoCo 4.2 · FP64    /    P = 30 s, no OU or learning    /    Z = same state with zero weights',fontsize=11,color=muted)
def title(x,y,k,h):
    fig.text(x,y,k,color='white',weight='bold',fontsize=12,bbox=dict(boxstyle='round,pad=.25',fc=ink,ec='none'))
    fig.text(x+.026,y,h,weight='bold',fontsize=14)
def ax(x,y,w,h):
    return fig.add_axes([x,y,w,h])
title(.046,.856,'A','A → B → A   /   paired speed differences')
title(.545,.856,'B','Quad8   /   knee servo gains at 30%')
a=ax(.154,.592,.324,.212)
a.grid(axis='x',color=line)
a.axvline(0,color=muted,lw=1)
for i,arm in enumerate(arms[:2]):
    for j,k in enumerate(['A1_pure-A1_zero','A2_pure-A2_zero','A2_pure-A1_pure','A2_relearn_30s-A1_first30s']):
        y=3-j+.13-.26*i;r=p[arm,k]
        a.errorbar(r['mean'],y,xerr=r['hi']-r['mean'],color=colors[i],capsize=3,lw=2,marker='o',ms=6,label=arm if j==0 else None)
a.set(yticks=range(4),yticklabels=['Online first 30 s\nA2 − A1','Retention\nA2 − A1','At recurrence\nA2 − Z2','After first A\nA1 − Z1'],xlim=(-100,120),ylim=(-.52,3.52),xlabel='Mean difference (mm/s)   ·   bars show ±2.04 SE')
a.legend(loc='lower left',bbox_to_anchor=(0,1.022),frameon=False,ncol=2,borderaxespad=0)
b=ax(.59,.592,.37,.212)
b.grid(axis='y',color=line)
for i,(field,label,co) in enumerate([('pre','Live, 240–270 s','#b5cbd5'),('pure','P','#127589'),('zero','Z','#d98a54')]):
    heights=[round(g['gain',arm][field]) for arm in arms]
    bars=b.bar(np.arange(4)+(i-1)*.247,heights,color=co,width=.225,label=label)
    b.bar_label(bars,labels=[f'{v:.0f}' for v in heights],fontsize=9,padding=3)
b.set(ylabel='Mean speed (mm/s)',xticks=np.arange(4),xticklabels=arms,ylim=(0,300))
b.legend(loc='lower left',bbox_to_anchor=(0,1.022),frameon=False,ncol=3,borderaxespad=0)
title(.046,.481,'C','Experience curves   /   Quad8')
title(.545,.481,'D','Reliability and same-state weight contribution')
handles=[Line2D([0],[0],lw=2,color=colors[i],marker='o',ms=4,ls='-' if i<2 else '--',label=arm) for i,arm in enumerate(arms)]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.27,.441),frameon=False,ncol=4,columnspacing=1.3)
for j,test in enumerate(['front','rear']):
    for k in range(2):
        c=ax(.092+.213*j,.273-.17*k,.18,.124)
        c.grid(axis='y',color=line)
        for i in [3,2,1,0]:
            z=[r for r in d['curves'] if r['arm']==arms[i] and r['test']==test]
            c.plot([r['seconds'] for r in z],[r['speed'] if k==0 else r['success']/32 for r in z],color=colors[i],lw=2 if i<2 else 1.45,marker='o',ms=4,ls='-' if i<2 else '--')
        c.set(xticks=[30,60,90,150,210],ylim=(-30,105) if k==0 else (-.03,.80))
        if not k:c.set_title(['Both front knees','Both rear knees'][j],fontsize=11,pad=5)
        else:
            c.axhline(20/32,color=muted,ls=':',lw=1)
            c.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            c.set_xlabel('Seconds after injury')
        if j==0:c.set_ylabel(['P speed (mm/s)','Success'][k])
for j,(field,label,hi,col) in enumerate([('success','Success   /   32',25,'#006b71'),('PZ','P − Z   /   mm/s',110,'#9c451e')]):
    z=ax(.626+j*.184,.189,.161,.212)
    matrix=np.array([[g[test,arm][field] for arm in arms] for test in ['front','rear','gain','crawler']])
    z.imshow(matrix,cmap=LinearSegmentedColormap.from_list('m',['#f1f5f7',col]),vmin=0,vmax=hi,aspect='auto')
    z.set(xticks=range(4),yticks=range(4),yticklabels=['Front','Rear','Gain','Crawler6'] if not j else ['']*4)
    z.set_xticklabels(['E3','E1c','Explore','Base'],rotation=30,ha='right')
    z.set_title(label,fontsize=11,pad=10)
    for sp in z.spines.values():sp.set_visible(False)
    for n in range(3):
        z.axvline(n+.5,color='white',lw=2);z.axhline(n+.5,color='white',lw=2)
    for (r,c),v in np.ndenumerate(matrix):
        z.text(c,r,f'{v:.1f}' if j else f'{v}',ha='center',va='center',color='white' if v>.55*hi else ink,weight='bold')
text='Stable T ≤ 150 s' + ''.join(f"     •     {a}   {g['front',a]['stable']} front / {g['rear',a]['stable']} rear" for a in arms[:2])
fig.text(.548,.104,text,fontsize=10,weight='bold')
fig.text(.548,.079,'T starts the first pair of successful probes. D uses the final probe only.',fontsize=10,color=muted)
fig.text(.046,.023,'Success requires an upright life and probe, ≥40 mm/s and ≥1 capture. Dotted line = 20/32 diagnostic threshold. Means include falls. Explore = Explore-Frozen, Base = Frozen-Base.',fontsize=10,color=muted)
fig.savefig('figures/e5_0_stage1_graduation_audit.png',dpi=190)
