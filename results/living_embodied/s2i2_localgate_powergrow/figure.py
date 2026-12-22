"""Six panels from the paired summaries. No physics or fitting."""
import runtime,subprocess
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors, ticker
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from pipeline import arms

def read(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))

def draw():
    if not Path('tmp/droid.ttf').exists():
        subprocess.run(['python3','-B','-c','import runtime,fitz;open("tmp/droid.ttf","wb").write(fitz.Font("china-s").buffer)'],check=True)
    font_manager.fontManager.addfont('tmp/droid.ttf')
    ink='#142E41';gray='#546F81'; grid='#DCE6EA'; bg='#EDF3F5'
    A='#657B90';B='#7562B2';C='#D26532';D='#007F79';pal=[A,B,C,D]
    plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'font.size':10.5,
        'text.color':ink,'axes.labelcolor':gray,'axes.titlecolor':ink,'axes.edgecolor':grid,
        'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
        'axes.unicode_minus':False,'axes.titlepad':10})
    summary=json.loads(Path('results/summary.json').read_text())
    seeds=read('paired_seeds')
    col=read('column_xray')
    ev=read('evolution')
    morph=read('imitation_by_morphology')
    skills=read('imitation_by_skill')
    def vals(a,key):return np.array([float(r[key]) for r in seeds if r['group']==a])
    def stat(a,k):return summary[a][k]
    fig=plt.figure(figsize=(19.6,15.5),facecolor=bg)
    ft=fig.text
    ft(.027,.956,'S2-I2   /   局部巩固与皮层扩容',fontsize=25,weight='bold')
    ft(.028,.928,'四臂独立选冠   ·   同一份 DNA 零重训改变容量   ·   32 个配对种子 × 5 个场地   ·   原生 MuJoCo FP64 盲测',fontsize=12,color=gray)
    for i,lab in enumerate(['A   固定 · 全局','B   固定 · 局部','C   生长 · 全局','D   生长 · 局部']):
        ft(.555+i*.108,.958,lab,fontsize=12,color=pal[i],weight='bold')
    ft(.973,.928,'误差线为跨种子均值 ± 1 SE，显著性见全局 Holm 表',ha='right',color=gray,fontsize=11)
    def box(i,title,sub):
        x=.022+.486*(i%2); y=.628-.292*(i//2); w=.47; h=.274
        fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.003,rounding_size=0.008',
                                     linewidth=0,facecolor='white',transform=fig.transFigure,zorder=-2))
        ft(x+.012,y+.244,'ABCDEF'[i],fontsize=15,color=D,weight='bold')
        ft(x+.032,y+.244,title,fontsize=14,weight='bold')
        ft(x+.013,y+.222,sub,fontsize=10.3,color=gray)
        def axis(l,b,ww,hh):
            ax=fig.add_axes([x+l*w,y+b*h,ww*w,hh*h])
            ax.grid(axis='y',color=grid,lw=.7)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
            return ax
        return axis
    def scale(ax,key,label,factor=1):
        for names,color,marker,style in [(['C-M8','C','C-M32'],C,'s','--'),(['D-M8','D','D-M32'],D,'o','-')]:
            y=np.stack([vals(a,key) for a in names])*factor
            ax.errorbar([0,1,2],y.mean(1),yerr=y.std(1,ddof=1)/np.sqrt(32),color=color,
                        fmt=marker+style,capsize=3,lw=2,ms=6,elinewidth=1.2)
        ax.set_xticks([0,1,2],['8','16','32'])
        ax.set_xlim(-.2,2.2)
        ax.set_title(label,fontsize=11.5)
        ax.set_xlabel('容量 M')
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    make=box(0,'零重训扩容后，模仿和早期适应如何变化？','每条线共享一份 256 B DNA，训练容量为 16。早期得分取受伤后的前 100 秒。')
    for j,(k,t,f) in enumerate([('imit_cos','模仿余弦',1),('imit_rel_pass','相对通过率 (%)',100),('early_K_rel','早期 K_rel',1)]):
        scale(make(.074+j*.33,.145,.235,.485),k,t,f)
    make=box(1,'受伤后继续可塑，能否优于冻结？','60 秒起冻结突触与价值。错示范组在学习和探针中接收错移、倒放的教师信号。')
    ax=make(.192,.112,.755,.61)
    for j,(a,fr,c) in enumerate([('A','A-NoPlastic',A),('B','B-NoPlastic',B),('D','D-NoPlastic',D),('D','D-WrongDemo',D)]):
        yy=3-j
        ax.plot([stat(fr,'imit_cos'),stat(a,'imit_cos')],[yy]*2,color=c,lw=2.4)
        for name,face in [(fr,'white'),(a,c)]:
            v=vals(name,'imit_cos')
            ax.errorbar(v.mean(),yy,xerr=v.std(ddof=1)/np.sqrt(32),fmt='o',mec=c,mfc=face,mew=1.8,ms=8,capsize=3,color=c)
    ax.set_yticks(range(4),['D / 错示范','D / 冻结','B / 冻结','A / 冻结'])
    ax.set_ylim(-.55,3.65)
    ax.set_xlabel('模仿余弦     ·     实心为可塑组，空心为对照组')
    ax.grid(axis='x',color=grid,lw=.7)
    make=box(2,'招募、路由集中度与每关节总重塑','招募曲线按秒统计。M16 与 M32 完全重合，两组 M32 都未招募到第 17 列。')
    ax=make(.055,.145,.305,.485)
    for names,c,style in [(['C-M8','C','C-M32'],C,'--'),(['D-M8','D','D-M32'],D,'-')]:
        for j,a in enumerate(names):
            u=[float(r['active']) for r in col if r['group']==a]
            ax.plot(range(331),u,style,color=c,lw=1.25,alpha=.65+.16*j,marker=['o','s','^'][j],ms=4,markevery=([45,145,245] if j==0 else [80,180,280] if j==1 else [110,210,310]))
    ax.set_yticks([0,2,4,6,8]);ax.set_xticks([0,60,160,270,330]);ax.set_xlim(0,330);ax.set_ylim(-.2,10.2)
    ax.legend(handles=[Line2D([],[],color=gray,ls='',marker=m,ms=4,label=l) for m,l in zip(['o','s','^'],['M8','M16','M32'])],ncol=3,frameon=False,fontsize=8.5,handletextpad=.1,columnspacing=.65,loc='upper center')
    ax.set_title('已招募列数',fontsize=11.5);ax.set_xlabel('生命时间 (秒)')
    scale(make(.448,.145,.2,.485),'sum_p2','路由集中度 Σp²')
    scale(make(.749,.145,.217,.485),'remodel_total','总重塑 (× 10⁻³)',1000)
    make=box(3,'形态迁移与双倍教师','每种形态分别计算模仿余弦。Quad8 汇总三个场地，Hex12 仅在冠军封存后启用。')
    ax=make(.08,.128,.887,.594)
    labels=['A','B','C','D','D-M32','D-DoubleScale']
    for j,a in enumerate(labels):
        v=[float(next(r['imit_cos'] for r in morph if r['group']==a and r['morphology']==m)) for m in ['Quad8','Crawler6','Hex12']]
        ax.bar(np.arange(3)+(j-2.5)*.132,v,width=.122,color=(pal+['#49B4AA','#164B59'])[j],label=['A','B','C','D','D · 32','D · 2×'][j])
    ax.set_xticks(range(3),['Quad8','Crawler6','Hex12'])
    ax.axhline(0,color=ink,lw=.7);ax.legend(ncol=6,frameon=False,loc='upper center',fontsize=9.6,columnspacing=1.2)
    ax.set_ylim(top=ax.get_ylim()[1]*1.23)
    make=box(4,'各技能的顺序平衡模仿与旧航点任务','前四列为模仿余弦，共用色标。末列为独立纯读克隆的航点通过率，单独着色。')
    names=['A','B','B-NoPlastic','C-M8','C','C-M32','D-M8','D','D-M32','D-NoPlastic','D-DoubleScale']
    sk=['Weave','Fig8','Switch','Orbit']
    data=np.array([[float(next(r['imit_cos'] for r in skills if r['group']==a and r['morphology']=='All' and r['skill']==s)) for s in sk] for a in names])
    for jj,(z,lab,left,width) in enumerate([(data,sk,.176,.61),(np.array([[100*stat(a,'waypoint_pass')] for a in names]),['航点 %'],.804,.16)]):
        ax=make(left,.045,width,.648);ax.grid(False)
        ax.imshow(z,cmap=colors.LinearSegmentedColormap.from_list('shade',['#F0F4F7',D if not jj else B]),aspect='auto')
        ax.set_xticks(range(len(lab)),lab);ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)),names if not jj else ['']*len(names),fontsize=9.2)
        for i,k in np.ndindex(z.shape):
            ax.text(k,i,format(z[i,k],'.1f' if jj else '.3f'),color='white' if z[i,k]>z.min()+.64*np.ptp(z) else ink,ha='center',va='center',fontsize=9.7)
        for edge in ax.spines.values():edge.set_visible(False)
    make=box(5,'75 代健康选育轨迹','RTX 5080   /   16,384 世界每代   /   每条细线为一次独立搜索，粗线为两次搜索均值。')
    ax=make(.09,.136,.87,.592)
    for j,a in enumerate('ABCD'):
        z=np.array([float(r['mean']) for r in ev if r['arm']==a]).reshape(75,2)
        ax.plot(range(1,76),z,color=pal[j],alpha=.26,lw=.8)
        ax.plot(range(1,76),z.mean(1),color=pal[j],lw=2,label=a)
    ax.set_xticks([1,15,30,45,60,75]);ax.set_xlim(1,75);ax.set_xlabel('代数');ax.set_ylabel('2U + 2K_rel')
    ax.legend(ncol=4,loc='lower right',frameon=False)
    ft(.023,.017,'S2-I2    /    1,228,800 条训练生命     ·     1,024 条健康选择生命     ·     2,080 条盲测生命     ·     8,320 个纯读克隆',color=gray,fontsize=10.3)
    ft(.974,.017,'记号 C、D 默认容量 16，M8 与 M32 仅改变容量上限。',ha='right',color=gray,fontsize=10.3)
    fig.savefig('figures/s2i2_localgate_powergrow.png',dpi=240)
    fig.savefig('tmp/preview.png',dpi=72)
    plt.close(fig)
if __name__=='__main__':draw()
