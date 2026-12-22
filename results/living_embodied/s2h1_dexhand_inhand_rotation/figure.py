import runtime,csv,json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MaxNLocator
font=next(Path('tmp/font').rglob('DroidSansFallbackFull.ttf'))
font_manager.fontManager.addfont(str(font))
ink='#162E42'
muted='#516777'
colors=['#74849A','#BD641B','#3061A0','#008674']
mpl.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=str(font)).get_name()],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'font.size':12,'lines.solid_capstyle':'round','legend.fontsize':10,'legend.frameon':False,'axes.unicode_minus':False})
def rows(file):return list(csv.DictReader(open('results/'+file+'.csv')))
ev=rows('evolution')
su=rows('summary')
def value(arm,k,scope='All'):
    return float(next(r[k] for r in su if r['arm']==arm and r['scope']==scope))
fig,plots=plt.subplots(3,2,figsize=(16,15),facecolor='#F2F6F7')
fig.subplots_adjust(left=.076,right=.968,bottom=.093,top=.858,hspace=.59,wspace=.22)
fig.text(.057,.944,'S2-H1    灵巧手在手转球    /    方向控制与零重训扩容',size=24,weight='bold')
fig.text(.058,.906,'75 代      1,228,800 条训练生命      256 B DNA      32 组配对盲考      16、20、24 自由度三手等权',size=14,color=muted)
def panel(i,title,y):
    ax=plots.flat[i]
    ax.set_title('ABCDEF'[i]+'    '+title,loc='left',fontsize=16,pad=14,weight='bold')
    ax.set_ylabel(y)
    ax.grid(axis='y',color='#DFE7EB',lw=.8)
    ax.tick_params(length=0,pad=6);ax.yaxis.set_major_locator(MaxNLocator(5))
    return ax
ax=panel(0,'纯读通过段集中在自旋轴','通过率（%）')
components=rows('components')
for j,(a,c) in enumerate(zip('ABCD',colors)):
    v=[100*int(r['passes'])/int(r['n']) for r in components if r['arm']==a and r['group']!='All']
    ax.bar(np.arange(4)+(j-1.5)*.2,v,.185,color=c,label=a)
ax.set_xticks(range(4),['±X','±Y','±Z','对角轴'])
ax.set_ylim(0,18);ax.legend(ncol=4,loc='upper left')
ax.text(0.5,1,'均为 0',ha='center',color=muted,fontsize=11)
ax.set_xlabel('每臂单轴组各 192 段，对角组 768 段')
for i,k,title,y in [(1,'signed','进化中的有符号群体均分','0.30 K₁ + 0.70 K₂')]:
    ax=panel(i,title,y)
    for a,c in zip('ABCD',colors):
        v=np.array([float(r[k]) for r in ev if r['arm']==a]).reshape(75,2).mean(1)
        ax.plot(np.arange(5,76),np.convolve(v,np.ones(5)/5,'valid'),label=a,lw=2,color=c)
    ax.set_xlabel('代数（近 5 代均值）');ax.legend(ncol=4)
    if i:ax.axhline(0,color=muted,lw=.8)
for i,title,columns in [(2,'三手全 14 态的在线与纯读',[('All','K_first','初学'),('All','K_fast','回访'),('All','K_read_signed','纯读')]),(3,'未见形态与方向的纯读',[('Hand24','K_read_signed','24 自由度'),('Diagonal','K_read_signed','对角轴'),('Hand24Diagonal','K_read_signed','两者交集')])]:
    ax=panel(i,title,'有符号 K')
    for j,(scope,k,label) in enumerate(columns):
        ax.bar(np.arange(4)+(j-1)*.24,[value(a,k,scope) for a in 'ABCD'],.225,label=label,color=['#94A4B7','#356BA4','#008674'][j])
    ax.axhline(0,c=muted,lw=.85);ax.set_xticks(range(4),list('ABCD'));ax.set_ylim(0,.16)
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.01))
for i,k,title,y in [(4,'active','容量上限与实际招募','在线回访末活跃柱数'),(5,'K_read_signed','同一冠军 DNA 的零重训扩容','三手全 14 态纯读 K')]:
    ax=panel(i,title,y)
    for j,(a,c) in enumerate(zip('ABCD',colors)):
        ms=[4,8,16,32] if j<2 else [0,4,8,16,32]
        ax.plot(ms,[value(a if m==16 else a+str(m),k) for m in ms],label=a,lw=1.8,c=c,marker='os^D'[j],mfc='white',mew=1.6)
    ax.set_xticks([0,4,8,16,32]);ax.set_xlabel('微柱容量 M');ax.legend(ncol=4)
plots.flat[3].text(2,.008,'≈ 0',ha='center',color=muted,fontsize=11)
fig.text(.06,.031,'A   平铺      B   平铺 + 载荷      C   主干残差      D   主干残差 + 载荷         |         纯读从相同终点分别克隆，每个方向持续 4 秒',color=muted,size=13)
fig.savefig('figures/s2h1_dexhand_inhand_rotation.png',dpi=220)
