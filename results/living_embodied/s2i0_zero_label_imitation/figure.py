"""Six-panel figure. No external fonts or data downloads."""
import runtime,subprocess
from pathlib import Path
import numpy as np,csv,json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from analysis import arms,bodies,skills,check
font=Path("cache/cjk.ttf")
if not font.exists():
    subprocess.run(["python3","-B","-c","import runtime,pymupdf;open('cache/cjk.ttf','wb').write(pymupdf.Font('china-s').buffer)"],check=True)
font_manager.fontManager.addfont(str(font))
ink='#142d42'; grey='#597184'; rule='#d7e2e8'
colors=['#4266a6','#813f94','#018b80','#d16324','#697b42','#679e9e','#c89368','#b3485f']
lines=['#2d67be','#d56829','#059379']
groups=['A','B','C','D','R8C','C−塑','D−塑','C错配']
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':rule,'xtick.color':grey,'ytick.color':grey,'text.color':ink,'axes.labelcolor':grey,
                     'axes.titlecolor':ink,'axes.grid':False,'font.size':10.5,'xtick.labelsize':10,'ytick.labelsize':9.5,
                     'axes.unicode_minus':False,'legend.frameon':False,'axes.axisbelow':True,'lines.solid_capstyle':'round'})
def read(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def grid(ax):
    ax.grid(axis='y',color=rule,lw=.65)
    ax.tick_params(length=0,pad=5)
    ax.spines['left'].set_visible(False)
    ax.axhline(0,lw=.7,color=grey,zorder=0)
def show(summary,morph,skill,teacher,series,evolution,path):
    fig=plt.figure(figsize=(18,15),facecolor='white')
    fig.text(.048,.96,'零动作标签的跨形态模仿',fontsize=25,weight='bold')
    fig.text(.95,.961,'S2-I0    /    StreamDNA    ·    252 B',ha='right',fontsize=16,color='#04796f',weight='bold')
    fig.text(.048,.935,'Quad8 教师   /   仅传递机身三通道感觉   /   32 个配对种子 × 5 个场地   /   270 秒分出只读克隆   /   误差线为种子均值 ± 1 SE',fontsize=12,color=grey)
    fig.add_artist(Line2D([.048,.953],[.919,.919],transform=fig.transFigure,color=ink,lw=1.1))
    left=.067;right=.554;width=.39
    def head(x,y,n,title):
        fig.text(x-.016,y,n,color='white',fontsize=13,weight='bold',bbox=dict(facecolor=ink,edgecolor='none',pad=4))
        fig.text(x+.011,y,title,fontsize=14.5,weight='bold')
    head(left,.887,'A','未见片段的实测速度   ·   C 组，种子 8101')
    head(right,.887,'B','盲测模仿   ·   八组只读回放')
    head(left,.597,'C','形态迁移   ·   方向对齐与图谱加权跟踪')
    head(right,.597,'D','各技能方向余弦   ·   每类两段')
    head(left,.32,'E','旧能力保留与代谢开销')
    head(right,.32,'F','温室进化   ·   两次重复的群体均值')
    ix=np.r_[1000:1500,3000:3500]
    traces=[teacher.reshape(-1,3)[ix]]+[series[f,ix] for f in [0,3,4]]
    palette=[ink]+lines
    for j,y in enumerate([.799,.734,.669]):
        ax=fig.add_axes([left,y,width,.05])
        for z,c in zip(traces,palette):
            for k in range(2):
                t=np.arange(500)/50+10*k
                v=z[k*500:(k+1)*500,j]
                ax.plot(t,v,color=c,lw=.32,alpha=.21)
                ax.plot(t.reshape(-1,25).mean(-1),v.reshape(-1,25).mean(-1),color=c,lw=1.25)
        grid(ax)
        ax.axvline(10,color=grey,ls='--',lw=.8)
        ax.set_xlim(0,20);ax.set_xticks([0,5,10,15,20])
        ax.set_ylabel(['vx  (m/s)','vy  (m/s)','0.2 ωz\n(rad/s)'][j],fontsize=9)
        if j!=2:ax.set_xticklabels([])
        else:ax.set_xticklabels(['0','Fig8  5 s','10 / 0','Orbit  5 s','10 s'])
    fig.legend([Line2D([],[],color=c,lw=2) for c in palette],['教师','Quad10','Crawler40','Hex170'],loc='center',bbox_to_anchor=(.255,.866),ncol=4,fontsize=10)
    fig.text(left,.628,'浅线为 50 Hz，深线为 0.5 秒均值。前片受损，后片修复。',fontsize=9.5,color=grey)
    cats=np.arange(8)
    def plotbars(ax,keys,labels,clrs,dat,err=None):
        for j,(key,label,c) in enumerate(zip(keys,labels,clrs)):
            v=np.array([float(r[key]) for r in dat])
            ax.bar(cats+(j-1)*.25,v,.232,color=c,label=label,
                   yerr=None if err is None else err[key],error_kw=dict(ecolor=ink,lw=.8,capsize=1.3))
        grid(ax);ax.set_xticks(cats,groups)
        ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,.98),fontsize=10)
    dat=[summary[k] for k in arms]
    seed=read('paired_seeds')
    keys=['imit_cos','imit_pass','imit_yaw_cos']
    se={k:np.array([float(r[k]) for r in seed]).reshape(8,32).std(1,ddof=1)/np.sqrt(32) for k in keys}
    ax=fig.add_axes([right,.67,width,.175])
    plotbars(ax,keys,['方向余弦','片段通过率','偏航相关'],lines,dat,se)
    fig.text(right,.63,'R8C 为零重训参照。−塑表示 60 秒起冻结突触和价值，错配组接收错误示范。',fontsize=9.5,color=grey)
    for j,key in enumerate(['imit_cos','imit_K']):
        ax=fig.add_axes([left,.465-.103*j,width,.075])
        for c,body in zip(lines,bodies):
            sel=[float(r[key]) for r in morph if r['morphology']==body]
            ax.plot(cats,sel,'o-',color=c,ms=4,lw=1.25,label=body)
        ax.set_xticks(cats,groups if j else ['']*8)
        ax.set_ylabel(['余弦','K (bit)'][j]);grid(ax)
        if not j:ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01))
    ax=fig.add_axes([right,.368,width*.925,.19])
    z=np.array([float(r['imit_cos']) for r in skill if r['morphology']=='All']).reshape(8,4).T
    cmap=LinearSegmentedColormap.from_list('turn',['#b54529','#f7f7ed','#006965'])
    im=ax.imshow(z,cmap=cmap,vmin=-1,vmax=1,aspect='auto')
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=10.5,color=ink if abs(v)<.60 else 'white')
    ax.set_xticks(cats,groups);ax.set_yticks(range(4),skills)
    ax.tick_params(length=0,pad=5)
    fig.colorbar(im,cax=fig.add_axes([right+width*.94,.368,.009,.19]),ticks=[-1,-.5,0,.5,1])
    ax=fig.add_axes([left,.173,width,.104])
    plotbars(ax,['waypoint_pass','Hex12_waypoint_pass','spin_cos'],['航点通过率','Hex12 航点通过率','旋转余弦'],lines,dat)
    ax.set_xticklabels([])
    ax=fig.add_axes([left,.094,width,.058])
    ax.bar(cats,[v['ATP_active'] for v in dat],color=colors,width=.59)
    grid(ax);ax.set_xticks(cats,groups);ax.set_ylabel('活跃 ATP',fontsize=10)
    for j,key in enumerate(['K','ATP_active']):
        ax=fig.add_axes([right,.2-.106*j,width,.078])
        for i,a in enumerate('ABCD'):
            v=np.array([float(r[key]) for r in evolution if r['arm']==a]).reshape(75,2)
            t=np.arange(1,76)
            ax.fill_between(t,v.min(1),v.max(1),alpha=.09,color=colors[i])
            ax.plot(t,v.mean(1),lw=1.55,color=colors[i],label=a)
        grid(ax);ax.set_ylabel(['K (bit)','活跃 ATP'][j]);ax.set_xlim(1,75)
        if j:ax.set_xticks([1,15,30,45,60,75]);ax.set_xlabel('世代')
        else:ax.set_xticks([]);ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,.98))
    fig.add_artist(Line2D([.048,.953],[.049,.049],transform=fig.transFigure,color=rule,lw=1))
    fig.text(.048,.026,'A / B 为分段常值目标，C / D 为物理示范。B / D 在选育时以总 ATP 折算 K。各组盲测均用相同真值评分。阴影表示两重复范围。',fontsize=11,color=grey)
    fig.savefig(path,dpi=280)
    plt.close(fig)
if __name__=='__main__':
    check('stage2','champion','frozen')
    show(json.load(open('results/summary.json')),read('imitation_by_morphology'),read('imitation_by_skill'),
         np.load('raw/demos_test.npz')['s_other'],np.load('raw/blind.npz')['series'],read('evolution'),'figures/s2i0_zero_label_imitation.png')
