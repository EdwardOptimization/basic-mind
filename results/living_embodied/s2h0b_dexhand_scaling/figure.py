import runtime,csv,json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
font=runtime.ROOT.parent/'s2i2_localgate_powergrow/tmp/droid.ttf'
fm.fontManager.addfont(str(font))
mpl.rcParams.update({'font.family':[fm.FontProperties(fname=str(font)).get_name(),'DejaVu Sans'],'axes.unicode_minus':False,'font.size':12,'axes.labelcolor':'#405565','xtick.color':'#405565','ytick.color':'#405565','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'legend.frameon':False})
def rows(s):return list(csv.DictReader(open('results/'+s+'.csv')))
pal=['#566E86','#7756AB','#C05422','#00796E']
ink='#132F46'
summary=rows('summary')
def get(labels,k,scope='All'):
    d={r['arm']:r[k] for r in summary if r['scope']==scope}
    return np.array([float(d[l]) for l in labels])
def label(a,m):return a if m==16 else a+str(m)
fig,axes=plt.subplots(3,2,figsize=(16,15),facecolor='#F2F6F7')
fig.subplots_adjust(left=.072,right=.972,bottom=.082,top=.868,hspace=.61,wspace=.21)
fig.text(.06,.946,'S2-H0b   |   灵巧手的六维操控、持续学习与零重训扩容',size=25,color=ink,weight='bold')
fig.text(.06,.91,'75 代   /   1,228,800 条训练生命   /   原生双精度盲考   /   每具手 32 个配对种子   /   三手等权',size=15,color='#486579')
def panel(i,t,y):
    ax=axes.flat[i]
    ax.grid(axis='y',color='#E2E9EC',lw=.85)
    ax.set_title('ABCDEF'[i]+'    '+t,loc='left',fontsize=16,pad=14,color=ink,weight='bold')
    ax.set_ylabel(y)
    ax.tick_params(length=0,pad=6)
    return ax
ax=panel(0,'演化中的群体均分','掌内保持率 × K')
e=rows('evolution')
for a,c in zip('ABCD',pal):
    y=[float(r['score']) for r in e if r['arm']==a]
    ax.plot(np.arange(3,76),np.convolve(y,np.ones(3)/3,'valid'),lw=1.9,c=c,label=a)
ax.set_xlabel('代数（近 3 代移动平均）')
ax.legend(ncol=4,fontsize=10)
ax=panel(1,'冻结纯读的方向保真度','移动态平均余弦')
X=np.arange(4)
for j,(s,c) in enumerate(zip(['Hand16','Hand20','Hand24'],['#8295A6','#3471B3','#CB632D'])):
    ax.bar(X+(j-1)*.24,get('ABCD','cos6D',s),width=.23,color=c,label=s)
ax.axhline(0,color='#7F959F',lw=.8)
ax.set_xticks(X,list('ABCD'))
ax.legend(ncol=3,fontsize=10)
M=[4,8,16,32,64]
for i,title,k,y in [(2,'容量上限与实际招募','active','生命末平均活跃柱数'),(3,'零重训扩容后的纯读表现','read_K','全 32 态平均 K')]:
    ax=panel(i,title,y)
    if i==2:
        ax.bar(range(5),M,color='#D8E3EA',width=.62,label='可用柱数')
        ax.plot(range(5),get([label('C',m) for m in M],k),color=pal[3],marker='o',lw=2.4,label='C 与 D · 三具手均为 1')
        ax.set_xticks(range(5),M)
        ax.set_xlabel('容量上限 M')
        ax.legend(loc='upper left',fontsize=11)
        continue
    for a,c in zip('CD',pal[2:]):
        labels=[label(a,m) for m in M]
        for scope,ls in [('All','-'),('Hand24','--')]:
            ax.plot(range(5),get(labels,k,scope),ls,lw=2.2,marker='o' if scope=='All' else 's',ms=6,c=c,label=a+' · '+('三手' if scope=='All' else scope))
    ax.set_xticks(range(5),M)
    ax.set_xlabel('容量上限 M')
    ax.legend(ncol=2,fontsize=9)
ax=panel(4,'未见 16 态的两次学习','在线 K')
for j,k in enumerate(['unseen_early','unseen_late']):
    ax.bar(X+(j-.5)*.33,get('ABCD',k),width=.32,color=['#91AAC0','#04796E'][j],label=['第一遍','第二遍'][j])
ax.set_xticks(X,list('ABCD'))
ax.set_ylim(0,.2)
ax.legend(ncol=2,fontsize=10,loc='upper right')
ax=panel(5,'切断肌腱与修复的配对差值','受伤分支 K 减同期健康 K')
for a,c in zip('ABCD',pal):
    g=get([a],'injury_drop')[0]
    ax.plot(range(3),[g,g+get([a],'recovery')[0],get([a],'repair_gap')[0]],marker='o',lw=2,c=c,label=a)
ax.axhline(0,color='#7F959F',lw=.8)
ax.set_xticks(range(3),['切断后首 60 秒','切断后末 60 秒','修复后 60 秒'])
ax.legend(ncol=4,fontsize=10)
fig.text(.06,.022,'A、B 固定八柱，C、D 按需招募。B、D 启用局部门控。K 将负投影截为零，随机运动也可能得分。精确配对检验见 paired_holm.csv。',color='#496579',size=12)
fig.savefig('figures/s2h0b_dexhand_scaling.png',dpi=210)
