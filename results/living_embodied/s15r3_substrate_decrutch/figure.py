"""Recreate the six panels from the sealed logs and verification record."""
import runtime
from pathlib import Path
import json,csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator

def main():
    font='/mnt/c/Windows/Fonts/msyh.ttc'
    if Path(font).exists():
        fm.fontManager.addfont(font)
        if Path('/mnt/c/Windows/Fonts/msyhbd.ttc').exists(): fm.fontManager.addfont('/mnt/c/Windows/Fonts/msyhbd.ttc')
        family=fm.FontProperties(fname=font).get_name()
    else:family='Noto Sans CJK SC'
    ink='#112e42';sub='#506679';grid='#e1e9ed'
    mpl.rcParams.update({'font.family':family,'font.size':11,'text.color':ink,
        'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,'axes.unicode_minus':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
    fig=plt.figure(figsize=(18,11),facecolor='#f1f5f7')
    fig.text(.035,.948,'S1.5-R3    去掉运动下限与物理先验后，能否保留迁移能力？',fontsize=23,weight='bold')
    fig.text(.036,.906,'240 B 共享遗传程序     /     温室进化 60 代     /     验证冻结后，32 个配对种子 × 5 场盲测',color=sub,fontsize=13)
    colors=['#425e8e','#da6b23','#008d82','#963f80']
    legend=['A  基线','B  去运动下限','C  去物理先验','D  两者都去']
    for j in range(4):
        fig.text(.607+(j%2)*.165,.954-(j//2)*.04,'━━  '+legend[j],color=colors[j],fontsize=13,weight='bold')
    boxes=[]
    for i in range(6):
        col=i%3
        x=.025+.321*col;y=.477 if i<3 else .068
        w=.307;h=.387
        boxes.append((x,y,w,h))
        fig.add_artist(FancyBboxPatch((x,y),w,h,transform=fig.transFigure,boxstyle='round,pad=.001,rounding_size=.01',
                                    facecolor='white',edgecolor='none',zorder=-2))
    def label(i,title,detail):
        x,y,w,h=boxes[i]
        fig.text(x+.015,y+h-.037,f'{i+1:02}    '+title,fontsize=15,weight='bold')
        fig.text(x+.015,y+h-.066,detail,color=sub,fontsize=10.7)
    def axes(i,l=.047,b=.049,w=.242,h=.246):
        x,y,*_=boxes[i]
        ax=fig.add_axes([x+l,y+b,w,h])
        ax.grid(axis='y',color=grid,lw=1)
        ax.tick_params(pad=6,labelsize=10)
        return ax
    def foot(i,text):
        x,y,*_=boxes[i];fig.text(x+.015,y+.014,text,fontsize=10,color=sub)
    S=json.loads(Path('results/summary.json').read_text())
    M=S['arms'];audit=json.loads(Path('results/audit.json').read_text())
    ev=list(csv.DictReader(open('results/evolution.csv')))
    rec=np.load('raw/blind.npz')['rec'].astype('d')
    def series(a,k):return np.asarray([float(r[k]) for r in ev if r['arm']==a]).reshape(60,2)
    label(0,'群体平均半径','实线为重复 0，虚线为重复 1，颜色代表实验臂')
    label(1,'探索噪声与超阈比例','上图为探索标准差的均方根，下图为半径 > 1 的比例')
    ax=axes(0,b=.069,h=.22);ax.axhline(1,color='#182f3b',lw=1.2,ls=':')
    sg=axes(1,b=.183,h=.109);fr=axes(1,b=.059,h=.094)
    for i,a in enumerate('ABCD'):
        for j,ls in enumerate(['-','--']):
            ax.plot(series(a,'mean_radius')[:,j],ls,lw=1.9,c=colors[i])
            sg.plot(series(a,'mean_sigma')[:,j],ls,lw=1.75,c=colors[i])
            fr.plot(series(a,'fraction_gt1')[:,j],ls,c=colors[i],lw=1.7)
    for axs in (ax,sg,fr):
        axs.set(xlim=(0,59),xticks=[0,10,20,30,40,50,59])
        axs.yaxis.set_major_locator(MaxNLocator(4))
    sg.tick_params(labelbottom=False)
    fr.set_ylim(-.05,1.05);fr.set_yticks([0,.5,1]);fr.yaxis.set_major_formatter(PercentFormatter(1,0))
    foot(0,'横轴为代次。点线是名义阈值，不能单独判定分岔。')
    foot(1,'首代为随机抽样。A、C 的半径始终大于 1。')
    label(2,'六向纯读召回','格内依次为命中率和平均余弦，指令每向持续 4 秒')
    label(3,'零样本航点迁移','五场通过率与平均进度，下方为 Hex12 通过率')
    for index,key in [(2,'hit6'),(3,'waypoint_pass')]:
        ax=axes(index,l=.066,b=.071,w=.223,h=.218)
        ax.grid(False)
        vals=np.asarray([M[a][key] for a in 'ABCD']).reshape(2,2)
        cm=LinearSegmentedColormap.from_list('c',['#eef6f8','#98d7cc','#0c6b72'])
        peak=max(.01,vals.max())
        ax.imshow(vals,cmap=cm,vmin=0,vmax=peak,aspect='auto')
        ax.set_xticks([0,1],['保留下限','去掉下限'])
        ax.set_yticks([0,1],['保留先验','去掉先验'])
        ax.axvline(.5,lw=3,c='white');ax.axhline(.5,lw=3,c='white')
        for j,a in enumerate('ABCD'):
            y,x=divmod(j,2);m=M[a]
            color='white' if vals[y,x]/peak>.72 else ink
            ax.text(x,y-.16,a+'   '+format(m[key],'.1%'),color=color,ha='center',va='center',weight='bold',fontsize=15)
            txt=f"余弦  {m['cos6']:.3f}" if index==2 else f"{m['waypoint_mm_s']:.1f} mm/s\nHex12  {m['Hex12_pass']:.1%}"
            ax.text(x,y+.17,txt,color=color,fontsize=11.5,ha='center',va='center')
    foot(2,'全程直立，且与单位指令的欧氏距离不超过 0.45。')
    foot(3,'60 秒全程直立，且平均进度不低于 40 mm/s。')
    label(4,'直立与伤后探索','上图为逐秒直立率，下图为探索方差相对伤前的倍数')
    top=axes(4,b=.183,h=.106);bottom=axes(4,b=.06,h=.094)
    for ax in [top,bottom]:
        ax.axvspan(20,40,fc='#fae6ce');ax.axvspan(60,300,fc='#f4eff6')
        ax.set(xlim=(0,330),xticks=[0,40,60,120,180,240,300,330])
        ax.yaxis.set_major_locator(MaxNLocator(3))
    top.tick_params(labelbottom=False)
    top.yaxis.set_major_formatter(PercentFormatter(1,1))
    bottom.axhline(1,c=sub,lw=1,ls=':')
    for i,a in enumerate('ABCD'):
        up=rec[i,...,3].mean((0,1))
        var=rec[i,...,7].mean((0,1))
        top.plot(np.arange(330)+.5,up,color=colors[i],lw=1.35,alpha=.9)
        bottom.plot(np.arange(330)+.5,var/var[50:60].mean(),color=colors[i],lw=1.35,alpha=.9)
    top.set_ylim(min(.98,rec[:4,...,3].mean((1,2)).min()-.01),1.01)
    top.set_yticks([.98,.99,1.0])
    foot(4,'橙色风暴期全部存活。紫色为受伤期，300 秒修复。')
    label(5,'独立核验与对照','原生 FP64 重编译，逆序回放选择与盲测')
    x,y,*_=boxes[5]
    err=max(r['max_abs'] for pair in audit['parity'].values() for a in pair['tests'] for r in a['parity'].values())
    vals=[('GPU 训练生命','983,040'),('回放记录逐字节一致','1,024 + 960'),('最大断路力','0.0'),
          ('逐拍最大动作误差',f'{err:.2e}'),('最慢控制 p99',f"{audit['slowest_p99_ms']:.4f} ms"),
          ('全局 Holm 显著项',f"{len(S['significant'])} / 100"),
          ('A / D 冻结突触后召回',f"{M['A-NoPlastic']['hit6']:.1%} / {M['D-NoPlastic']['hit6']:.1%}")]
    for j,(k,v) in enumerate(vals):
        fig.text(x+.018,y+.273-.034*j,k,color=sub,fontsize=11.5)
        fig.text(x+.286,y+.273-.034*j,v,color=ink,ha='right',weight='bold',fontsize=11.5)
    foot(5,'工程通过不代表两种处理等效。')
    fig.text(.033,.026,'第 3、4 图各按本图最大通过率着色。第 5 图的探索曲线用群体均值作比，统计检验按种子先作比。两个冻结对照自第 60 秒停止突触更新。',fontsize=11,color=sub)
    fig.savefig('figures/s15r3_substrate_decrutch.png',dpi=170)
    plt.close(fig)
if __name__=='__main__':main()
