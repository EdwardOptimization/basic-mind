from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
import stats
font=FontProperties(fname='/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf')
import matplotlib.font_manager as fm
fm.fontManager.addfont(font.get_file())
ink='#172e42';muted='#516478';grid='#deE6eb';colors=['#687B96','#CE722E','#007F79','#965896']
labels=['Rho','Vol','Dual','Dual 冻突触']
plt.rcParams.update({'font.family':['DejaVu Sans',font.get_name()],'font.size':11,'axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c6d3dc','axes.labelcolor':ink,
    'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.unicode_minus':False,
    'legend.frameon':False,'axes.axisbelow':True,'figure.facecolor':'#f5f8fa','savefig.facecolor':'#f5f8fa'})
def make():
    c,o,w=stats.frames()
    sm=json.loads((R/'summary.json').read_text())
    au=json.loads((R/'audit.json').read_text())
    curves=np.load('raw/curves.npz')['curves']
    fig=plt.figure(figsize=(18,11))
    gs=fig.add_gridspec(2,3,left=.052,right=.974,top=.838,bottom=.135,wspace=.27,hspace=.53)
    fig.text(.05,.941,'S1.5-R0   |   掌控覆盖率与行为天花板',fontsize=24,weight='bold')
    fig.text(.05,.898,'Fixed-21   /   240 B   /   零 PPO     ·     每臂 2 次独立演化，冻结 1 个冠军     ·     32 组配对盲种 × 5 个伤场',fontsize=13,color=muted)
    for i in range(4):
        x=.628+i*.084
        fig.text(x,.941,'●',fontsize=16,color=colors[i]);fig.text(x+.016,.942,labels[i],fontsize=12)
    def panel(ax,letter,title):
        ax.set_title(letter+'    '+title,fontsize=14,loc='left',pad=15,color=ink)
        ax.grid(axis='y',color=grid,lw=.8)
        ax.tick_params(length=3)
    def note(ax,text):
        ax.text(0,-.228,text,transform=ax.transAxes,fontsize=10,color=muted,va='top')
    ax=fig.add_subplot(gs[0,0]);panel(ax,'A','第 270 秒的自主行为库')
    for i,a in enumerate(A[:3]):
        p=c[c.arm==a]
        ax.scatter(p.adapt_V,p.adapt_rho,s=23,alpha=.45,color=colors[i],lw=0)
        ax.scatter(p.adapt_V.mean(),p.adapt_rho.mean(),s=98,edgecolor=ink,lw=.9,color=colors[i],marker='D',zorder=5)
    ax.set(xlabel='天花板体积 V  (bits)',ylabel='掌控覆盖率 ρ',ylim=(-.03,1.04))
    note(ax,'菱形为臂均值。Rho 严格石头   %d / 160'%sm['arms'][A[0]]['All']['stones'])
    ax=fig.add_subplot(gs[0,1]);panel(ax,'B','零探索纯读  |  平均余弦与命中数')
    xx=np.arange(7)
    for i,a in enumerate(A[:3]):
        p=o[o.arm==a].groupby('command').agg({'cosine':'mean','hits':'sum'}).loc[stats.DIRECTIONS]
        ax.bar(xx+(i-1)*.25,p.cosine,width=.23,color=colors[i])
        for j,v in enumerate(p.hits):ax.text(j+(i-1)*.25,.96,str(int(v)),transform=ax.get_xaxis_transform(),color=colors[i],ha='center',va='top',fontsize=9,weight='bold')
    ax.axhline(0,color=ink,lw=.7)
    lo,hi=ax.get_ylim();ax.set_ylim(lo-.03*(hi-lo),hi+.22*(hi-lo))
    ax.set_xticks(xx,['前','后','左移','右移','左旋','右旋','起伏']);ax.set_ylabel('4D 方向余弦')
    note(ax,'上方数字为命中窗数。每向 640 窗，起伏 960 窗')
    pair=gs[0,2].subgridspec(2,1,hspace=.16)
    top=fig.add_subplot(pair[0]);bottom=fig.add_subplot(pair[1],sharex=top)
    panel(top,'C','Dual 连续生命  |  逐秒均值')
    x=np.arange(1,331)
    for k,ax,col,label in [(0,top,colors[2],'掌控覆盖率 ρ'),(4,bottom,'#a75228','探索方差 × 10³')]:
        data=curves[2,:,:,:,k].mean(axis=0)*(1000 if k==4 else 1)
        ax.axvspan(30,60,color='#edc983',alpha=.35);ax.axvspan(60,300,color='#e6ecf1',alpha=.7)
        ax.axvline(60,color=muted,lw=1,ls='--');ax.axvline(300,color=muted,lw=1,ls='--')
        ax.plot(x,data.mean(axis=0),lw=1.5,color=col)
        q=np.quantile(data,[.1,.9],axis=0)
        ax.fill_between(x,*q,color=col,alpha=.17)
        ax.set_ylabel(label,fontsize=10);ax.set_xlim(0,330);ax.set_xticks([0,60,120,180,240,300,330])
        ax.yaxis.set_major_locator(MaxNLocator(4))
    top.tick_params(labelbottom=False)
    bottom.set_xlabel('生命时间 (s)   |   黄色为风暴，灰色为伤期')
    bottom.text(0,-.51,'色带为跨场平均后 32 个种子的 10%–90% 分位',transform=bottom.transAxes,fontsize=10,color=muted)
    ax=fig.add_subplot(gs[1,0]);panel(ax,'D','未见 Hex12  |  第 270 秒')
    for i,a in enumerate(A):
        p=c[(c.arm==a)&(c.field==F[-1])]
        for j,key in enumerate(['adapt_V','adapt_K']):
            v=p[key];x=i+(j-.5)*.32
            ax.bar(x,v.mean(),width=.3,color=colors[i],alpha=1 if j==0 else .47)
            ax.scatter(x+np.linspace(-.095,.095,len(v)),v,s=7,color=ink,alpha=.3,lw=0)
    ax.set_xticks(range(4),['Rho','Vol','Dual','冻突触']);ax.set_ylabel('体积 (bits)')
    note(ax,'深色为天花板 V，浅色为已知体积 ρV。点为盲种')
    ax=fig.add_subplot(gs[1,1]);panel(ax,'E','零样本追点  |  纯读径向进度')
    for i,a in enumerate(A):
        v=w[w.arm==a].groupby('field').read_mm_s.mean().loc[F]
        ax.bar(np.arange(5)+(i-1.5)*.20,v,width=.185,color=colors[i])
    ax.set_xticks(range(5),['前膝','后膝','增益','爬行体','六足'])
    ax.axhline(0,lw=.8,color=ink);ax.set_ylabel('进度 (mm/s)')
    note(ax,'通过数 / 160   '+ '   ·   '.join('%s %d'%(labels[i],sm['arms'][a]['All']['passes']) for i,a in enumerate(A)))
    ax=fig.add_subplot(gs[1,2]);panel(ax,'F','工程验证  |  独立重编译与回放')
    ax.set_axis_off()
    rows=[('每臂训练 / 终选生命','40,960 / 256'),('盲考主生命 / 纯读克隆','1,280 / 1,280'),
        ('通道置换最大误差','%.2e'%au['permutation_max']),('姿态轴 / 奇对称误差 / 漂移','4 / 0 / 0'),
        ('断连力矩最大值','0.0'),('最慢单例 p99  /  上限','%.4f / 0.2 ms'%au['slowest_instance_p99_ms']),
        ('全局 Holm 拒绝数','%d / %d'%(sm['holm_rejections'],sm['comparisons']))]
    for j,(k,v) in enumerate(rows):
        y=.94-.141*j
        ax.text(0,y,k,transform=ax.transAxes,va='center',fontsize=11)
        ax.text(1,y,v,transform=ax.transAxes,va='center',ha='right',weight='bold',color=colors[2],fontsize=12)
        ax.plot([0,1],[y-.065]*2,color=grid,lw=1,transform=ax.transAxes)
    note(ax,'工程通过与科学命题判定分开报告')
    fig.text(.05,.017,'V 为二阶矩的对数行列式代理量。命中要求整秒直立且 4D 距离 ≤ 0.45。追点通过要求主生命和克隆直立，纯读进度 ≥ 40 mm/s。',color=muted,fontsize=11)
    fig.savefig('figures/s15r0_mastery_rho_coverage.png',dpi=205)
if __name__=='__main__':make()
