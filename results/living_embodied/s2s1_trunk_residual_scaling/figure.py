import runtime
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MaxNLocator
from analysis import *
from trajectories import evolution
font_manager.fontManager.addfont(str(runtime.ROOT.parent/'s2s0_embodied_scaling/tmp/droid.ttf'))
ink='#122940';grey='#556e80';bg='#f5f7f8'
palette=['#687886','#4675c4','#c27030','#008173']
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':ink,'text.color':ink,'xtick.color':grey,'ytick.color':grey,'font.size':11.5,'axes.titleweight':'bold','axes.titlecolor':ink,'lines.solid_capstyle':'round'})
fig,axs=plt.subplots(2,3,figsize=(18,10.8),facecolor=bg)
fig.subplots_adjust(left=.058,right=.978,bottom=.118,top=.797,hspace=.42,wspace=.235)
fig.text(.045,.925,'S2-S1    /    共享主干能让新招募的微柱改善回访与回忆吗？',fontsize=23,weight='bold')
fig.text(.046,.879,'冻结 256 B DNA    ·    训练容量 16    ·    32 个配对种子    ·    3 种身体等权    ·    误差带为均值 ± 1 SE',color=grey,fontsize=13)
for i,title in enumerate(['A   平铺 + 全局','B   平铺 + 局部','C   主干 + 全局','D   主干 + 局部']):
    fig.text(.53+.114*i,.925,title,color=palette[i],weight='bold',fontsize=12)
data=evolution()
by=collect(False)
for j,(ax,title) in enumerate(zip(axs.flat,['训练中两次重复的招募轨迹','扩容后实际招募柱数','快速回访    K_fast','纯读方向    cos_read','纯读有符号速度    K_read','D 臂纯读速度与未见迁移'])):
    ax.set_title('ABCDEF'[j]+'    '+title,loc='left',pad=13,fontsize=14)
    ax.set_facecolor('white');ax.grid(axis='y',color='#e0e9ed',lw=1)
    ax.tick_params(length=0,pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if j==0:
        for i,a in enumerate(arms):
            for r in range(2):
                ax.plot(np.arange(1,76),data['active'][:,i,r],'-' if not r else '--',color=palette[i],alpha=.88,lw=2.3 if i==3 else 1.4)
        ax.set(xlim=(1,75),ylim=(0,17),xticks=[1,15,30,45,60,75],xlabel='代数    实线为重复 1，虚线为重复 2')
        continue
    ax.set(xticks=np.arange(6),xticklabels=ladder['D'],xlabel='微柱容量 M',xlim=(-.25,5.25))
    ax.axvline(3,color='#bbc9d2',ls=':',lw=1.5)
    if j>1:ax.axhline(0,color='#a3b6bd',lw=1)
    if j==5:
        groups=zip(['all','novel','transfer'],['D']*3,['总体','未见航向','Hex12'],[palette[3],'#845495','#c27030'])
    else:groups=zip(['all']*4,arms,arms,palette)
    for i,(scope,a,label,color) in enumerate(groups):
        ms=ladder[a]
        x=np.arange(6-len(ms),6)
        y=np.stack([by[scope,a+str(m)][['','active','K_fast','cos_read','K_read_signed','K_read_signed'][j]] for m in ms])
        mu=y.mean(1);se=y.std(1,ddof=1)/np.sqrt(32)
        ax.fill_between(x,mu-se,mu+se,color=color,alpha=.12,lw=0)
        ax.plot(x,mu,color=color,marker=['s','^','D','o'][i],mec='white',mew=.7,lw=2.3,ms=6.5,label=label)
    if j==5:ax.legend(loc='best',frameon=False,fontsize=10)
fig.text(.046,.032,'训练中每个点为当代种群均值。盲考柱数取第 304 秒克隆前的终值。横轴为离散容量，0 仅对共享主干定义。未见航向按三体汇总，Hex12 包含全部 32 态。',color=grey)
fig.savefig('figures/s2s1_trunk_residual_scaling.png',dpi=210)
