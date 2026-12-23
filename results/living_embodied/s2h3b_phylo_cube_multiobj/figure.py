import runtime,csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from pathlib import Path
font=Path('tmp/DroidSansFallbackFull.ttf')
if not font.exists():
    import shutil
    src=next((runtime.ROOT.parent/'s2h3_dexhand_cube_multiobj/tmp/font').rglob(font.name))
    shutil.copyfile(src,font)
font_manager.fontManager.addfont(str(font))
ink='#162d42';muted='#506678';bg='#f5f7fa'
mpl.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=str(font)).get_name()],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'font.size':11,'legend.fontsize':10,'axes.unicode_minus':False,'figure.facecolor':bg})
def read(s):
    with open('results/'+s+'.csv') as f:return list(csv.DictReader(f))
def build():
    rows=read('summary')
    stats={(r['arm'],int(r['hand']),r['object'],int(r['capacity']),r['scope']):r for r in rows if r['mode']=='Full'}
    evo=read('evolution')
    cut={r['arm']:r for r in read('recovery') if r['hand']=='0'}
    colors=['#5b87c7','#ad70a1','#147363','#d95626','#364358']
    names=['A  冷启动 · 球','B  冷启动 · 多形','C  续演 · 球','D  续演 · 多形','Z  H2-D 零样本']
    arms='ABCDZ'
    def val(a,k='K',n=0,o='RoundedCube',m=16,s='All'):
        return float(stats[a,n,o,m,s][k])
    fig,axes=plt.subplots(2,3,figsize=(19,11))
    fig.subplots_adjust(left=.057,right=.975,top=.765,bottom=.115,wspace=.27,hspace=.42)
    fig.text(.054,.927,'S2-H3b    从球体到圆角方块，系统发育续演带来了什么？',fontsize=24)
    fig.text(.055,.877,'256 B 共享控制器    /    90 代 × 16,384 条生命    /    32 个配对盲考种子    /    16、20、24 自由度灵巧手',color=muted,fontsize=14)
    for i,name in enumerate(names):fig.text(.055+i*.185,.82,'●  '+name,color=colors[i],fontsize=14)
    def panel(i,title,grid=True):
        ax=axes.flat[i]
        ax.set_title(f'0{i+1}   '+title,loc='left',pad=12,fontsize=14)
        if grid:ax.grid(axis='y',color='#e5ebf1')
        ax.tick_params(length=0,pad=6)
        return ax
    ax=panel(0,'进化适应度  /  对数刻度')
    for i,a in enumerate(arms[:4]):
        y=np.array([float(r['score']) for r in evo if r['arm']==a]).reshape(90,2)
        x=np.arange(1,91)
        ax.fill_between(x,y.min(1),y.max(1),color=colors[i],alpha=.17)
        ax.plot(x,y.mean(1),color=colors[i],lw=2)
    ax.set_yscale('log')
    ax.set_xticks([1,15,30,45,60,75,90]);ax.set_xlabel('代数')
    ax.set_xlim(1,90)
    def heat(ax,z,xs,percent=False):
        cm=LinearSegmentedColormap.from_list('scale',['#eef4f7','#98d3cf','#006861','#073953'])
        lo=min(z.min(),0.);hi=max(.01,z.max())
        ax.imshow(z,aspect='auto',cmap=cm,vmin=lo,vmax=hi)
        ax.set_xticks(range(len(xs)),xs)
        ax.set_yticks(range(5),list(arms))
        for (y,x),v in np.ndenumerate(z):
            ax.text(x,y,f'{v:.2%}' if percent else f'{v:z.3f}',ha='center',va='center',fontsize=10.3,color='white' if (v-lo)/(hi-lo)>.57 else ink)
    heat(panel(1,'14 态纯读 K  /  末列为双未见',False),np.array([[val(a,o=o) for o in ['Sphere','RoundedCube','CapsuleObj']]+[val(a,n=24,o='UnseenBlock')] for a in arms]),['球','圆角方块','胶囊','24 × 90 g'])
    heat(panel(2,'圆角方块  /  严格通过率',False),np.array([[val(a,'pass',s=s) for s in ['X','Y','Z','Diagonal','All']] for a in arms]),['±X','±Y','±Z','对角','全部'],True)
    x=np.arange(5)
    heat(panel(3,'换面率  /  各容量双达标均为零',False),np.array([[val(a,'face_change',m=m) for m in [0,4,8,16,32]] for a in arms]),['M0','M4','M8','M16','M32'],True)
    ax=panel(4,'断腱 30 秒  /  伤末 K 减伤初 K')
    for j,(k,lab,color) in enumerate([('recovery_30s','可塑','#147363'),('NP_recovery_30s','禁塑','#9aaeba'),('did','差中差','#d95626')]):
        ax.bar(x+(j-1)*.255,[float(cut[a][k]) for a in arms],width=.24,color=color,label=lab)
    ax.axhline(0,lw=1,color=muted);ax.set_xticks(x,list(arms));ax.margins(y=.21);ax.legend(ncol=3,frameon=False,loc='upper left')
    ax=panel(5,'圆角方块  /  零重训扩容后的 K')
    ms=[0,4,8,16,32]
    for i,a in enumerate(arms):
        ax.plot(x,[val(a,m=m) for m in ms],lw=2,marker='o',ms=5,color=colors[i])
    ax.set_xticks(x,ms);ax.set_xlabel('容量 M（等距列示）')
    fig.text(.055,.038,'阴影为两次进化重复的范围。双未见为 Hand24 × 90 g，其他盲考对三手等权。换面要求全程留掌且朝上面切换。五策略断腱恢复差中差均未通过全局 Holm 校正。',color=muted,fontsize=11.5)
    fig.savefig('figures/s2h3b_phylo_cube_multiobj.png',dpi=225)
if __name__=='__main__':build()
