import runtime,csv,json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.lines import Line2D
font=next(Path('../s2h1_dexhand_inhand_rotation/tmp/font').rglob('DroidSansFallbackFull.ttf'))
font_manager.fontManager.addfont(str(font))
ink='#182F44'
muted='#50667C'
colors=['#65758B','#BD5918','#3265B2','#008673']
mpl.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=str(font)).get_name()],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'font.size':12,'lines.solid_capstyle':'round','legend.fontsize':10,'legend.frameon':False,'axes.unicode_minus':False})
def rows(file):return list(csv.DictReader(open('results/'+file+'.csv')))
ev=rows('evolution')
su={(r['arm'],r['scope']):r for r in rows('summary')}
def val(arm,scope='All',key='K_read_signed'):
    return float(su[arm,scope][key])
arms='ABCD'
fig,plots=plt.subplots(3,2,figsize=(16,15),facecolor='#F2F6F7')
fig.subplots_adjust(left=.075,right=.97,bottom=.098,top=.858,hspace=.59,wspace=.205)
fig.text(.055,.95,'S2-H2     灵巧手能沿三个轴定向翻滚吗？',fontsize=26,weight='bold')
fig.text(.055,.916,'每冠 256 B    /    120 代    /    1,966,080 条生命    /    三种手型 × 32 组配对盲考种子',color=muted,fontsize=14)
fig.legend([Line2D([],[],lw=4,color=c) for c in colors],['A   平层','B   平层 + 载荷','C   共享主干','D   共享主干 + 载荷'],loc='center right',bbox_to_anchor=(.973,.937),ncol=4)
def setup(ax,title,y):
    ax.set_title(title,loc='left',pad=14,fontsize=15,weight='bold')
    ax.set_ylabel(y)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis='y',color='#DFE7EC',lw=.9)
    ax.tick_params(length=0,pad=7)
    ax.margins(x=.045,y=.15)
def bars(ax,labels,values):
    x=np.arange(len(labels))
    for i,c in enumerate(colors):
        ax.bar(x+.19*(i-1.5),values[i],width=.175,color=c)
    ax.axhline(0,c=ink,lw=.65)
    ax.set_xticks(x,labels)
a,b,c,d,e,f=plots.ravel()
setup(a,'01    群体平均适应度 · 两次进化重复','训练适应度')
for ar,col in zip(arms,colors):
    q=np.array([float(r['score']) for r in ev if r['arm']==ar]).reshape(120,2)
    a.fill_between(np.arange(1,121),q.min(1),q.max(1),color=col,alpha=.1)
    a.plot(np.arange(1,121),q.mean(1),color=col,lw=2)
a.set_xticks([1,20,40,60,80,100,120]);a.set_xlabel('代')
setup(b,'02    终点克隆纯读 · 分轴净进度','有符号 K')
axes=['X','Y','Z','Diagonal']
labels=['±X','±Y','±Z','未见对角']
bars(b,labels,[[val(i,s) for s in axes] for i in arms])
setup(c,'03    严格通过 · K ≥ 0.2 且 cos ≥ 0.5','通过率')
bars(c,labels,[[val(i,s,'pass_read') for s in axes] for i in arms])
c.set_ylim(0,max(.02,c.get_ylim()[1]));c.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
setup(d,'04    跨手型与重物 · 14 态纯读','有符号 K')
bars(d,['16 关节','20 关节','24 关节','90 g 全手','90 g / 24'],[[val(i,'Hand16'),val(i,'Hand20'),val(i,'Hand24'),val(i+'-90g'),val(i+'-90g','Hand24')] for i in arms])
setup(e,'05    零重训扩容 · 训练上限为 16','14 态纯读 K')
for ar,col in zip(arms,colors):
    start=int(ar in 'AB')
    e.plot(range(start,5),[val(ar+(str(m) if m!=16 else '')) for m in [0,4,8,16,32][start:]],color=col,marker='o',lw=2)
e.set_xticks(range(5),['0','4','8','16','32']);e.set_xlabel('微柱容量 M')
setup(f,'06    干预对照 · 按原目标评分','14 态纯读 K')
bars(f,['正常','禁突触更新','反向目标','双倍单位'],[[val(i+s) for s in ['','-NoPlastic','-WrongTarget','-DoubleScale']] for i in arms])
fig.text(.056,.042,'阴影为训练两重复的范围。纯读从同一终点分别克隆 14 次，每次 4 秒。除专列条件外，盲考均为 60 g，三手型等权。',fontsize=12,color=muted)
fig.savefig('figures/s2h2_dexhand_balanced_3axis.png',dpi=220)
