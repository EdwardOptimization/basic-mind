from analysis import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
for name in ['msyh.ttc','msyhbd.ttc']:fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+name)
mpl.rcParams.update({'font.family':fm.FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc').get_name(),'axes.unicode_minus':False,'font.size':11,'text.color':'#132c42','axes.labelcolor':'#43566a','xtick.color':'#43566a','ytick.color':'#43566a','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bfccd2'})
colors=['#175e92','#c75026']
labels=['Quad8','Crawler6','Hex12']
fig,axs=plt.subplots(2,3,figsize=(15,8.65))
fig.subplots_adjust(left=.062,right=.978,wspace=.255,hspace=.57,top=.795,bottom=.145)
fig.text(.041,.932,'288 B 身体控制器  |  镜像改善部分方向精度，未提高在线修复增益',weight='bold',size=21)
fig.text(.042,.881,'真实三维接触模拟    /    原生 MuJoCo 4.2.0 · FP64    /    完整冻结后盲测    /    Hex12、重载和双手均未参与进化',size=11,color='#43566a')
fig.legend([Line2D([],[],color=c,marker=m,lw=0,ms=9) for c,m in zip(colors,'os')],['A   Spinal-3F','B   Mirror-Body'],loc='upper right',bbox_to_anchor=(.985,.967),ncol=2,frameon=False,columnspacing=.8,handletextpad=.1)
data=[life(b) for b in bodies]
tests={r['test']:float(r['holm']) for r in csv.DictReader(open('results/paired_holm.csv'))}
def panel(ax,idx,title,unit,values,keys,xt=labels):
 ax.set_title('ABCDEF'[idx]+'   '+title,loc='left',pad=13,weight='bold',fontsize=14)
 ax.set_ylabel(unit,fontsize=10)
 ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
 ax.grid(axis='y',lw=.75,color='#e2e8ec')
 ax.tick_params(length=0,pad=6)
 ax.set_axisbelow(True);ax.axhline(0,color='#a8b6c1',lw=.9)
 ax.set_xlim(-.49,len(xt)-.51)
 ax.set_xticks(range(len(xt)),xt)
 low=min(0,values.min());high=values.max();span=high-low
 ax.set_ylim(low-.08*span,high+.23*span)
 for j,z in enumerate(values):
    pts=z.mean(1)
    ax.plot([j-.112,j+.112],pts,color='#96a6b0',linewidth=1.8,zorder=1)
    for a in (0,1):
        x=j+(.112 if a else -.112)
        ax.scatter(x+np.array([-.037,0,.037]),z[a],s=28,color=colors[a],alpha=.4,linewidth=0,zorder=3)
        ax.scatter(x,pts[a],marker='os'[a],s=91,edgecolor='white',lw=1.15,color=colors[a],zorder=4)
    if tests[keys[j]]<.05:ax.text(j,z.max()+span*.045,'*',ha='center',va='bottom',fontsize=16,weight='bold')
for i,(title,unit,mode,k) in enumerate([
 ('完整身体的六向运动','有向综合投影 K','Plastic','K'),('方向精度','六向平均余弦','Plastic','cos6'),('断肢后 30 秒的在线修复','可塑与冻结的双重差分','Plastic','DiD'),('接回后最后 15 秒','有向综合投影 K','Plastic','re_late'),('躯干质量增至 2.5 倍','有向综合投影 K','Heavy','K')]):
 values=np.stack([m[mode][k].mean(1).reshape(2,3) for m in data])
 panel(axs.flat[i],i,title,unit,values,[b+'.BA.'+('Heavy' if mode=='Heavy' else k) for b in bodies])
hands=np.stack([np.load('raw/hand%d.npz'%n)['x'][:,:,0].mean(1).reshape(2,3) for n in (16,24)])
panel(axs.flat[5],5,'零样本转球诊断','14 向匹配分数（无量纲）',hands,['hand16.BA.K','hand24.BA.K'],['Hand16','Hand24'])
fig.text(.042,.057,'大点为三条进化线均值，小点为各线均值。每线配对 32 个生命种子，手部为 16 个。星号标示臂间双侧精确 Wilcoxon 检验通过全局 Holm 校正（83 项，α = 0.05）。',size=10,color='#43566a')
fig.savefig('figures/s3_body_b1_lphi_mirror.png',dpi=240)
fig.savefig('tmp/preview.png',dpi=84)
