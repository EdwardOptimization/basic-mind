import runtime
from pathlib import Path
import csv,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter
font=next(Path('tmp/font').rglob('DroidSansFallbackFull.ttf'))
font_manager.fontManager.addfont(str(font))
ink='#182c40';muted='#48617a';bg='#f2f6f9'
colors=['#547DA8','#283F84','#E28830','#008879']
names=['A  球体 · 平铺','B  球体 · 主干','C  多形 · 平铺','D  多形 · 主干']
mpl.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=str(font)).get_name()],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'font.size':11,'legend.fontsize':10,'axes.unicode_minus':False,'figure.facecolor':bg})
def rows(name):
    return list(csv.DictReader(open('results/'+name+'.csv')))
S=rows('summary')
R=rows('recovery')
C='RoundedCube'
arms='ABCD'
def vals(key,scope='All',obj=C,n=0,cap=16):
    return np.array([float(r[key]) for r in S if r['scope']==scope and r['hand']==str(n) and r['object']==obj and r['mode']=='Full' and r['capacity']==str(cap)])
fig,aa=plt.subplots(2,3,figsize=(18,10))
fig.subplots_adjust(left=.05,right=.98,bottom=.115,top=.76,wspace=.22,hspace=.42)
fig.text(.05,.925,'S2-H3    灵巧手在多种物体上的旋转学习与断腱恢复',fontsize=25)
fig.text(.05,.877,'每冠 256 B    /    120 代    /    1,966,080 条正式生命    /    3 种手型 × 32 组配对盲考种子',color=muted,fontsize=13)
for i in range(4):fig.text(.05+i*.19,.82,'●  '+names[i],color=colors[i],fontsize=14)
def panel(j,title,y):
    ax=aa.flat[j]
    ax.set_title(title,loc='left',pad=13,fontsize=14)
    ax.grid(axis='y',color='#dfe8ef')
    ax.set_ylabel(y)
    ax.tick_params(length=0,pad=6)
    return ax
def bars(ax,labels,values):
    x=np.arange(len(labels))
    for j,col in enumerate(colors):
        ax.bar(x+(j-1.5)*.19,np.array(values)[:,j],width=.173,color=col)
    ax.set_xticks(x,labels)
    ax.axhline(0,color='#93a7b7',lw=.8)
ax=panel(0,'01   各自课程上的进化','群体平均适应度')
y=np.array([float(v['score']) for v in rows('evolution')]).reshape(120,4,2)
for i,col in enumerate(colors):
    t=np.arange(1,121)
    ax.fill_between(t,y[:,i].min(1),y[:,i].max(1),color=col,alpha=.12)
    ax.plot(t,y[:,i].mean(1),color=col,lw=2)
ax.set_xticks([1,30,60,90,120]);ax.set_xlabel('代数')
ax=panel(1,'02   圆角方块 · 纯读跟踪','有符号 K')
bars(ax,['14 态','±X','±Y','±Z','对角'],[vals('K',k) for k in ['All','X','Y','Z','Diagonal']])
ax=panel(2,'03   圆角方块 · 通过与换面','比例')
bars(ax,['单态','三轴覆盖','六向覆盖','换面','通过且换面'],[vals(k) for k in ['pass','three','six','face_change','pass_flip']])
ax.set_yticks(np.arange(5)*.01);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax=panel(3,'04   未见 Hand24 · 跨物体','14 态纯读 K')
bars(ax,['球体','圆角方块','胶囊','90 g 棱块'],[vals('K',obj=o,n=24) for o in ['Sphere',C,'CapsuleObj','UnseenBlock']])
ax=panel(4,'05   圆角方块 · 零重训扩容','14 态纯读 K')
for i,col in enumerate(colors):
    ys=[vals('K',cap=k)[i] for k in [4,8,16,32]]
    if i%2:ys.insert(0,vals('K',cap=0)[i//2])
    ax.plot(np.arange(5-len(ys),5),ys,color=col,marker='o',lw=2)
ax.set_xticks(range(5),['0','4','8','16','32']);ax.set_xlabel('容量 M')
ax=panel(5,'06   持续断腱 · 末 10 秒减首 10 秒','跟踪增量 ΔK')
bars(ax,['可塑','禁塑','差中差'],[[float(r[k]) for r in R if r['hand']=='0'] for k in ['recovery_30s','NP_recovery_30s','did']])
fig.text(.05,.036,'阴影为两次进化重复的范围。除 04 外，盲考对三种手型等权。每个终点克隆 14 次独立纯读。换面要求全程留掌，且先后有两个不同的面朝上（法向竖直分量 ≥ 0.9）。',fontsize=11,color=muted)
Path('figures').mkdir(exist_ok=True)
fig.savefig('figures/s2h3_dexhand_cube_multiobj.png',dpi=210)
