from pathlib import Path
import json,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import to_rgb
j=json.loads(Path('results/summary.json').read_text())
arms=j['arms']; names=['FastDrop','Orig','E3','Explore-Frozen','Frozen-Base']
g={(r['arm'],r['test']):r for r in j['groups']}
s={(r['arm'],r['test']):r for r in j['safety'] if r['scope']=='end'}
ts=['aba','front','rear','gain','crawler','transfer']; labs=['ABA','前膝','后膝','增益','爬行','Hex12']
ink='#182f44'; muted='#51697e'; red='#b23e24'; teal='#007c76'; bg='#eff4f6';grid='#dae5ec'
colors=[teal,'#d67728','#4260a0','#876694','#8598aa']
mpl.rcParams.update({'font.family':['DejaVu Sans','Noto Serif CJK SC'],'font.size':11,'axes.edgecolor':grid,'axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(18,14),facecolor=bg)
fig.text(.028,.957,'E5.6    /    J18r1 快降滤波与权重保持',fontsize=23,weight='bold',va='center')
fig.text(.028,.925,'k = 3    ·    32 颗配对盲种    ·    四场 72 / 128    ·    修复结束直立仍有 4 次超时',size=13,color=muted)
fig.legend([Line2D([0],[0],color=c,lw=5) for c in colors],names,ncols=3,loc='upper right',bbox_to_anchor=(.975,.98),frameon=False,fontsize=11,columnspacing=1.5)
def panel(i,title,desc):
 x=.024+(i%2)*.485;y=.624-(i//2)*.294
 fig.add_artist(FancyBboxPatch((x,y),.464,.272,boxstyle='round,pad=.004,rounding_size=.009',transform=fig.transFigure,fc='white',ec='none',zorder=-1))
 fig.text(x+.012,y+.244,'ABCDEF'[i],color=teal,weight='bold',fontsize=15)
 fig.text(x+.034,y+.244,title,fontsize=15,weight='bold')
 fig.text(x+.012,y+.218,desc,color=muted,fontsize=10.5)
 return x,y
def axis(x,y,ox=.039,w=.41):
 a=fig.add_axes([x+ox,y+.037,w,.164]);a.grid(axis='y',color=grid,lw=.7);a.set_axisbelow(True);return a
x,y=panel(0,'故障复用    /    纯读均速  mm/s','A2 直立首召 25/25，A1 成功后保留 13/15。E3 末列为旧权重回填。')
a=axis(x,y);xx=np.arange(5)
for i,h in enumerate(arms[:3]):
 v=[g[h,'aba'][k] for k in ['A1_P','B_P','A2_P','A2_Z','A2_old' if i==2 else 'A2_S']]
 bars=a.bar(xx+(i-1)*.245,v,.225,color=colors[i]);a.bar_label(bars,fmt='%.0f',padding=3,fontsize=10)
a.set_xticks(xx,['A1 P','B P','A2 P','A2 Z','S / old']);a.set_ylim(0,91);a.set_yticks(range(0,81,20))
x,y=panel(1,'五场可靠性    /    成功颗数','每场 32 颗。虚线标出 20/32 参考线，Hex12 不计入四场合计。')
a=axis(x,y);a.axhline(20,ls='--',lw=1,color=muted,alpha=.5,zorder=0)
for i,h in enumerate(arms):
 v=[g[h,t]['success'] for t in ts[1:]]
 b=a.bar(xx+(i-2)*.17,v,.155,color=colors[i]);a.bar_label(b,padding=2,fontsize=9)
a.set_xticks(xx,labs[1:]);a.set_ylim(0,28);a.set_yticks([0,5,10,15,20,25])
x,y=panel(2,'经历效率    /    各探针成功颗数','横轴为伤后秒数。T 取首对相邻成功的起点，未达记 240 s。')
for u,t in enumerate(['front','rear']):
 a=axis(x,y,.031+u*.225,.188)
 for i,h in enumerate(arms[:3]):
  v=[r['passed'] for r in j['curves'] if r['arm']==h and r['test']==t]
  a.plot([30,60,90,150,210],v,marker=['o','s','^'][i],lw=2,color=colors[i],ms=5)
 a.set_ylim(0,28);a.set_xticks([30,60,90,150,210]);a.set_yticks([0,5,10,15,20,25]);a.text(.035,.895,['双前膝','双后膝'][u],weight='bold',transform=a.transAxes)
x,y=panel(3,'保持分叉    /    150 s 成功者到 210 s 仍成功','同状态分叉。深色为 Cont，浅色为 Hold150，空心点为 Cont 末态换回旧权重。')
a=axis(x,y,.044,.39);xx=np.arange(4)
for i,(h,t) in enumerate([(h,t) for h in [arms[0],arms[2]] for t in ts[1:3]]):
 f=next(r for r in j['fork_groups'] if r['arm']==h and r['test']==t and r['subset']=='at150')
 n=f['n'];c=colors[0 if i<2 else 2]
 for u,k in enumerate(['cont_ok','hold_ok']):
  val=f[k];v=val/n*100
  a.bar(i+u*.34-.17,v,.30,color=c,alpha=[1,.38][u])
  a.text(i+u*.34-.17,v+2 if u else v-12,f'{val}/{n}',ha='center',fontsize=10,color=ink if u else 'white',weight='bold')
 a.scatter(i-.17,100*f['cw150_ok']/n,facecolor='white',edgecolor=ink,s=38,zorder=4,lw=1.4)
a.set_xticks(xx,['快降 前膝','快降 后膝','E3 前膝','E3 后膝']);a.set_yticks([0,25,50,75,100],['0','25%','50%','75%','100%']);a.set_ylim(0,108)
def matrix(x,y,cols,vs,labels,bottom):
 a=fig.add_axes([x+.008,y+.033,.448,.174]);a.axis('off')
 n=len(cols);w=.84/n
 for j,col in enumerate(cols):a.text(.155+w*(j+.5),.95,col,ha='center',va='center',fontsize=10.5)
 for i,(vs0,lab) in enumerate(zip(vs,labels)):
  yy=.785-i*.172
  a.text(.002,yy,lab,va='center',fontsize=10,color=colors[i],weight='bold')
  for b,(txt,color,p) in enumerate(vs0):
   a.add_patch(plt.Rectangle((.155+b*w,yy-.078),w-.004,.156,fc=(1-p)*np.ones(3)+p*np.array(to_rgb(color)),ec='none'))
   a.text(.155+w*(b+.5),yy,txt,ha='center',va='center',size=10,weight='bold' if color==red else 'normal',color=red if color==red else ink)
 fig.text(x+.013,y+.012,bottom,fontsize=10,color=muted)
x,y=panel(4,'修复安全    /    结束瞬间直立','每格为超时次数 / 事件数。延迟按修复窗内最后活动拍末计算，超过 200 ms 标红。')
vs=[]
for h in arms:
 row=[]
 for t in ts+['all']:
  r=s[h,t];hot=r['late']>0;row.append((f"{r['late']}/{r['n']}",red if hot else teal,.14 if hot else .055))
 vs.append(row)
matrix(x,y,labs+['合计'],vs,names,'快降最慢 620 ms，原版 1,800 ms，E3 20,200 ms。ABA 含两次修复。')
x,y=panel(5,'读出贡献与控制开销    /    P − Z 及 p99','前六列为同状态清零读出后的速度差（mm/s），末列为最慢生命活动拍 p99（ms）。')
vs=[]
for h in arms:
 row=[]
 for t in ts:
  v=g[h,t]['PZ'];row.append((f'{v:+.1f}' if v else '0',red if v<0 else teal,.04+.31*abs(v)/80))
 p=j['totals'][h]['p99'];row.append((f'{p:.4f}' if p else '—',muted,.11));vs.append(row)
matrix(x,y,labs+['p99'],vs,names,'阈值为 0.2 ms。纯底座无活动拍。P − Z 只测克隆时读出权重的即时贡献。')
fig.text(.024,.009,'E5.6    /    5101–5132     •     MuJoCo 4.2 FP64    /    FP32 controller     •     0 new training     •     开发门槛未全过，按授权进行诊断',color=muted,fontsize=10)
fig.savefig('figures/e5_6_j18_fastdrop_and_retention.png',dpi=210)
