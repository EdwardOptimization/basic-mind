import runtime
from analysis import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
def draw():
    if not Path('tmp/droid.ttf').exists():
        env=dict(os.environ)
        env['PATH']=os.pathsep.join(p for p in env['PATH'].split(os.pathsep) if 'gpu_physics' not in p)
        subprocess.run(['python3','-B','-c','import runtime,fitz;open("tmp/droid.ttf","wb").write(fitz.Font("china-s").buffer)'],check=True,env=env)
    font_manager.fontManager.addfont('tmp/droid.ttf')
    palette=['#60758a','#9c599e','#dc7120','#00877d']
    ink='#18344c'
    mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11,'axes.titleweight':'bold'})
    fig,ax=plt.subplots(2,3,figsize=(17,10),facecolor='#f1f5f8')
    fig.subplots_adjust(top=.81,bottom=.1,left=.058,right=.972,wspace=.26,hspace=.42)
    fig.text(.042,.926,'S2-S0    /    同一份具身 DNA 扩容后，快速回访和纯读回忆有改善吗？',fontsize=23,weight='bold')
    fig.text(.043,.88,'32 个配对种子    ·    8 航向 × 4 侧向负载    ·    训练容量 16    ·    阴影为跨种子均值 ± 1 SE',fontsize=12)
    for i,title in enumerate(['A  固定·全局','B  固定·局部','C  生长·全局','D  生长·局部']):
        fig.text(.565+.103*i,.88,title,color=palette[i],weight='bold',fontsize=12)
    for a,name in zip(ax.flat,['A   训练期快速回访','B   终点实际招募','C   全部 32 态 · 快速回访','D   全部 32 态 · 冻结纯读','E   未见航向 · 冻结纯读','F   Hex12 · 快速回访']):
        a.grid(axis='y',color='#e1e9ee');a.set_title(name,loc='left',pad=12);a.tick_params(length=0,pad=7)
    logs=rows('results/evolution.csv')
    for i,c in enumerate(palette):
        y=np.array([float(z['K_p2']) for z in logs if z['arm']==ARMS[i]]).reshape(75,2).mean(1)
        ax[0,0].plot(np.arange(1,76),y,lw=.7,color=c,alpha=.25)
        ax[0,0].plot(np.arange(5,76),np.convolve(y,np.ones(5)/5,'valid'),color=c,lw=2)
    ax[0,0].set(xlabel='代数',ylabel='K_p2')
    data=collect()
    for a,key,sub in zip(list(ax.flat)[1:],['active','K_fast','K_read_signed','K_read_signed','K_fast'],['all','all','all','novel','all']):
        for i,letter in enumerate('CD',2):
            vals=np.array([metrics(data[letter+str(m)],sub)[key] for m in CAPS])
            vals=vals[:,2,:] if a is ax[1,2] else vals.mean(1)
            y=vals.mean(1);se=vals.std(1,ddof=1)/np.sqrt(32)
            x=np.arange(5)
            a.fill_between(x,y-se,y+se,color=palette[i],alpha=.15)
            a.plot(x,y,'-o' if i==2 else '--s',lw=2.2,color=palette[i],markersize=7 if i==2 else 5)
        a.set_xticks(x,CAPS);a.set(xlabel='容量 M',ylabel='招募柱数' if key=='active' else key)
        if key=='active':
            a.axhline(16,ls=':',color=ink)
            a.set_ylim(0,18)
            a.set_yticks([1,4,8,12,16])
            a.text(.5,.52,'C 与 D 各档均为 1 柱',transform=a.transAxes,ha='center',fontsize=14,weight='bold')
            a.text(.97,.91,'训练容量',transform=a.transAxes,ha='right')
        else:a.axhline(0,ls=':',color=ink,alpha=.5)
    fig.text(.043,.025,'A 为两重复均值，粗线为 5 代移动平均。B–E 对三具身体等权。F 仅未见身体。正式检验采用配对精确符号秩与全局 Holm 校正。',fontsize=11)
    fig.savefig('figures/s2s0_embodied_scaling.png',dpi=220)
if __name__=='__main__':
    import os
    draw()
