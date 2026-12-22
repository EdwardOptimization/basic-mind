import runtime
import json, csv
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

font = Path("/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf")
font_manager.fontManager.addfont(font)
ink = "#183246"
teal = "#007b78"
amber = "#bf581b"
colors = ["#476a88", "#2c8877", "#bc651d", "#734fa0"]
mpl.rcParams.update(
    {
        "font.family": font_manager.FontProperties(fname=font).get_name(),
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#b2c3cc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.unicode_minus": False,
        "legend.frameon": False,
    }
)


def load(s):
    return json.loads(Path("results/" + s + ".json").read_text())


q = load("summary")

s = q["arms"]
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory
from pipeline import arms
fig,axes=plt.subplots(2,3,figsize=(19.8,11.5))
fig.subplots_adjust(left=.049,right=.975,bottom=.114,top=.812,wspace=.33,hspace=.55)
fig.patch.set_facecolor('#f8fafb')
fig.text(.041,.931,'同构微柱能否替代专用振荡器？',fontsize=27,weight="normal")
fig.text(.96,.935,'S1.5–R5     /     2 × 2     +     4 组干预',fontsize=15,ha='right',color=teal)
fig.text(.042,.891,'A    振荡器 · 固定 8        B    振荡器 · 在线招募        C    共享循环核 · 固定 8        D    共享循环核 · 在线招募',fontsize=14)
fig.text(.96,.891,'32 个配对种子    /    5 场逆境    /    270 秒克隆',ha='right',fontsize=13)
names=arms[:4]
short=['A','B','C','D','A 冻结','D 冻结','B–32','D–32']
def heading(ax,code,title,note):
    ax.text(0,1.13,code,transform=ax.transAxes,color=teal,fontsize=14,weight="normal")
    ax.text(.104,1.13,title,transform=ax.transAxes,color=ink,fontsize=15,weight="normal")
    ax.text(0,1.033,note,transform=ax.transAxes,color='#486377',fontsize=10.8)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
def grid(ax):
    for sp in ax.spines.values(): sp.set_visible(False)

ax=axes[0,0]
heading(ax,'01','六向召回','上行为命中率，下行为方向余弦。每格 160 条生命。')
mat=np.array([s[k]['direction_hit'] for k in names])
cmap=LinearSegmentedColormap.from_list('route',['#edf4f6','#91cec6','#00645e'])
vmax=max(.1,np.max(mat))
ax.imshow(mat,cmap=cmap,vmin=0,vmax=vmax,aspect='auto')
for i,j in np.ndindex(4,6):
    c='white' if mat[i,j]>.73*vmax else ink
    ax.text(j,i-.12,f'{mat[i,j]:.1%}',ha='center',va='center',color=c,weight="normal")
    ax.text(j,i+.19,f"{s[names[i]]['direction_cos'][j]:.2f}",ha='center',va='center',color=c,fontsize=10)
ax.set_xticks(range(6),['前','后','左','右','左旋','右旋'])
ax.set_yticks(range(4),names)
grid(ax)

ax=axes[0,1]
heading(ax,'02','前进、停住、反向','每段 4 秒。前后两段看方向余弦，停段看残余速率。')
ax.set_xlim(0,4);ax.set_ylim(-.6,3.6)
for i,k in enumerate(names):
    y=3-i
    for x,key in [(.6,'forward_cos'),(3.4,'backward_cos')]:
        v=s[k][key]
        ax.barh(y,v*.5,left=x-.23,height=.35,color=colors[i],alpha=.82)
        ax.vlines(x-.23,y-.22,y+.22,color=ink,lw=.8)
        ax.text(x+.47,y,f'{v:.2f}',ha='right',va='center',fontsize=11)
    ax.text(2,y,f"{s[k]['hold_err']:.1f}",ha='center',va='center',weight="normal",color=colors[i],fontsize=13)
    ax.axhline(y-.5,lw=1,color='#e6edf2')
ax.axvspan(1.35,2.65,color='#edf3f6',zorder=-1)
ax.set_xticks([.6,2,3.4],['前进','停段 mm/s ↓','后退'])
ax.set_yticks(range(4),names[::-1])
grid(ax)

ax=axes[0,2]
heading(ax,'03','零样本航点通过率','60 秒含修复，直立且推进 ≥ 40 mm/s。六足为留出体型。')
for j,(key,label,col) in enumerate([('waypoint_pass','五场',teal),('Hex12_pass','仅 Hex12',amber)]):
    vals=[s[k][key] for k in arms]
    bars=ax.barh(np.arange(8)+(j-.5)*.36,vals,.32,color=col,label=label)
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],fontsize=8,padding=3,color=col)
ax.set_yticks(range(8),short);ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1,0))
ax.set_xlim(0,max(.12,1.23*max(max(s[k]['waypoint_pass'],s[k]['Hex12_pass']) for k in arms)))
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.10),ncol=2,fontsize=10)
ax.grid(axis='x',color='#e3eaec');grid(ax)

ax=axes[1,0]
heading(ax,'04','共享 2 × 2 循环谱','虚线为单位圆。半透明点为两重复初值，实色为冠军。')
e=q['eigen']
ax.set_aspect('equal',adjustable='datalim')
ax.add_patch(Circle((0,0),1,fill=False,ls='--',edgecolor='#728b99'))
ax.axhline(0,lw=.7,color='#c3d0d5');ax.axvline(0,lw=.7,color='#c3d0d5')
for label,obj,c in [('初值 0',e['gen0']['0'],colors[0]),('初值 1',e['gen0']['1'],colors[1]),('C',e['C'],colors[2]),('D',e['D'],colors[3])]:
    for key,mark in [('W','o'),('J','X')]:
        roots=np.array(obj[key]['values'])
        ax.scatter(roots[:,0],roots[:,1],marker=mark,alpha=.60 if len(label)>1 else 1,
            s=68,c=c,edgecolors='white',linewidths=.7,zorder=3)
ax.margins(.20)
for i,k in enumerate('CD'):
    ax.text(.735,.58-.17*i,f"{k}  谱半径\nW  {e[k]['W']['radius']:.3f}   J0  {e[k]['J']['radius']:.3f}",
        transform=ax.transAxes,color=colors[i],fontsize=9,va='center')
ax.set_xlabel('实部     /     圆点 W     叉号 J0')
ax.set_ylabel('虚部')
ax.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=k) for k,c in zip(['初值 0','初值 1','C','D'],colors)],ncol=1,loc='upper left',fontsize=9)
grid(ax)

ax=axes[1,1]
heading(ax,'05','在线招募与零重训扩容','活跃柱数均值。色带标出风暴与伤期，虚线为容量 32。')
ax.axvspan(20,40,color='#f8e9d8');ax.axvspan(60,300,color='#eff3f6')
for idx,col,ls,marker in [(6,colors[1],'--','o'),(7,colors[3],'--','s'),(1,colors[1],'-','.'),(3,colors[3],'-','.'),(5,'#7d8992',':','x')]:
    r=s[arms[idx]]['columns']
    ax.plot(r['times'],r['mean'],ls,marker=marker,c=col,lw=1.8,label=short[idx],
        ms=6,mfc='none' if ls=='--' else col)
ax.set_xticks([0,40,70,150,210,270,330])
ax.set_xlim(-5,335);ax.set_ylim(bottom=-.3)
ax.set_xlabel('出生后时间（秒）')
ax.legend(ncol=3,loc='upper left',fontsize=9,bbox_to_anchor=(0,1),columnspacing=1)
ax.set_ylim(top=ax.get_ylim()[1]*1.28)
ax.grid(axis='y',color='#dfe7ea');grid(ax)

ax=axes[1,2]
heading(ax,'06','可塑性与扩容的配对差','相对对照的平均变化（百分点）。星号为全局 Holm 通过。')
with open('results/paired_holm.csv') as fp:
    r={(x['contrast'],x['metric']):x for x in csv.DictReader(fp)}
contrasts=['A-A_NoPlastic','D-D_NoPlastic','B_M32-B','D_M32-D']
keys=['hit6','waypoint_pass','Hex12_pass']
diff=np.array([[100*float(r[c,k]['mean_delta']) for k in keys] for c in contrasts])
v=max(abs(diff).max(),.01)
ax.imshow(diff,vmin=-v,vmax=v,aspect='auto',cmap=LinearSegmentedColormap.from_list('d',['#c16b28','#f5f7fa','#06766d']))
for i,j in np.ndindex(diff.shape):
    star=' *' if int(r[contrasts[i],keys[j]]['reject']) else ''
    x=diff[i,j]
    ax.text(j,i,(f'{x:+.2f}' if x else '0.00')+star,ha='center',va='center',color='white' if abs(x)>.68*v else ink,fontsize=13,weight="normal")
ax.set_yticks(range(4),['A − 冻结','D − 冻结','B 32 − 16','D 32 − 16'])
ax.set_xticks(range(3),['六向命中','五场航点','六足航点'])
grid(ax)
fig.text(.041,.028,'冻结仅作用于伤后突触五态。扩容沿用同一份冠军 DNA，实际招募数由终身输入决定。',color='#466278',fontsize=11)
fig.text(.96,.028,'原生 FP64 盲测    /    1,280 条生命    +    3,840 份纯读副本',ha='right',color='#466278',fontsize=11)
fig.savefig('figures/s15r5_microcolumn_cortex.png',dpi=240,facecolor=fig.get_facecolor())
