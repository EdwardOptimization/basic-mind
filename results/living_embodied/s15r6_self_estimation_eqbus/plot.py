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
fig.text(.041,.931,'去掉外部评分与感官特权后，还能学会运动吗？',fontsize=27,weight="normal")
fig.text(.96,.935,'S1.5–R6     /     2 × 2     +     4 组干预',fontsize=15,ha='right',color=teal)
fig.text(.042,.891,'A    外评 · 原始        B    外评 · 平等总线        C    自估 · 原始        D    自估 · 平等总线',fontsize=14)
fig.text(.96,.891,'32 个配对种子    /    5 场逆境    /    270 秒克隆',ha='right',fontsize=13)
names=arms[:4]
short=['A','B','C','D','A 冻结','D 冻结','C 5 Hz','D 5 Hz']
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
heading(ax,'02','零样本航点通过率','每组五场合计 160 条，未见 Hex12 为其中 32 条。')
y=np.arange(8)[::-1]
for i,(a,j) in enumerate(zip(arms,y)):
    val=s[a]['waypoint_pass']
    h=s[a]['Hex12_pass']
    ax.barh(j,val,height=.55,color=colors[[0,1,2,3,0,3,2,3][i]],alpha=1 if i<4 else .53)
    ax.scatter(h,j,s=36,marker='D',color=ink,edgecolor='white',linewidth=.7,zorder=4,clip_on=False)
    ax.text(1.02,j,f'{val:.1%}   {h:.1%}',transform=ax.get_yaxis_transform(),va='center',fontsize=10)
ax.set_yticks(y,short)
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.set_xlim(0,max(.1,max(max(s[a]['waypoint_pass'],s[a]['Hex12_pass']) for a in arms)*1.09))
ax.grid(axis='x',color='#dfebee')
ax.set_xlabel('色条为五场，菱形为 Hex12')
ax.set_position([.383,.538,.202,.274])

def table(ax,rows,columns,values,fmt):
    ax.set_xlim(-.5,len(columns)-.5)
    ax.set_ylim(len(rows)-.5,-.5)
    ax.set_xticks(range(len(columns)),columns)
    ax.set_yticks(range(len(rows)),rows)
    for i,row in enumerate(values):
        ax.axhspan(i-.5,i+.5,color='#ecf3f6' if i%2==0 else 'white',lw=0)
        for j,v in enumerate(row):
            ax.text(j,i,fmt[j].format(v),ha='center',va='center',color=ink,fontsize=11)
    grid(ax)
ax=axes[0,2]
heading(ax,'03','走、停、反向','运动段为方向余弦，停段为残余速率，越低越好。')
table(ax,short,['前进','停 (mm/s)','后退','双命中'],
      [[s[a][k] for k in ('forward_cos','hold_err','backward_cos','switch_hit')] for a in arms],
      ['{:+.2f}','{:.2f}','{:+.2f}','{:.1%}'])

def readcsv(name):
    with open('results/'+name+'.csv') as fp:return list(csv.DictReader(fp))
phases=['birth','storm','pre','wake','adapt','repair']
labels=['出生','风暴','伤前','唤醒','适应','修复']
xray=readcsv('self_est_xray')
def series(data,a,k):
    return np.array([np.mean([float(r[k]) for r in data if r['arm']==a and r['phase']==w]) for w in phases])
ax=axes[1,0]
heading(ax,'04','内部感官差异 E','六个窗口内逐拍平均。盲拍的差异仅供旁路记录。')
for i in [2,3,6,7]:
    ax.plot(labels,series(xray,arms[i],'E_t'),marker='o' if i<4 else 's',ls='-' if i<4 else '--',
            color=colors[i%4],lw=1.75,ms=4,label=short[i])
ax.grid(axis='y',color='#dfebee')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=4,fontsize=10,columnspacing=1)
ax.set_ylim(bottom=0)

ax=axes[1,1]
heading(ax,'05','双去除组 D 的脑内状态','V 为差分价值，预测误差与探索方差各用自身单位。')
dq=readcsv('w_dq_xray')
one=[r for r in dq if int(r['joint'])==0]
vals=np.stack([series(xray,'D',k) for k in ('V_t','err_pred','sigma2')]+[series(one,'D','all_joint_mean_abs')],axis=1)
table(ax,labels,['V','预测误差','探索方差','速度权重绝对值'],vals,
      ['{:+.3f}','{:.3f}','{:.5f}','{:.4f}'])
ax.tick_params(axis='x',labelsize=10)

ax=axes[1,2]
heading(ax,'06','哪些配对差异通过全局校正？','深色为双侧精确检验通过 Holm 校正（120 项）。')
tests=readcsv('paired_holm')
p=np.array([float(r['p_holm']) for r in tests]).reshape(10,12)
ax.imshow((p<=.05).astype(float),cmap=mpl.colors.ListedColormap(['#e6eef1',teal]),vmin=0,vmax=1,aspect='auto')
for i,j in np.argwhere(p<=.05):
    ax.text(j,i,'+' if float(tests[12*i+j]['mean_delta'])>0 else '−',va='center',ha='center',color='white',fontsize=11)
ax.set_xticks(range(12),['自估','总线','交互','B−A','C−A','D−A','D−B','D−C','A−冻','D−冻','稀−C','稀−D'],rotation=45,ha='right',fontsize=9)
ax.set_yticks(range(10),['命中','余弦','旋转','停速','航点','进度','六足','直立','K270','唤醒'],fontsize=10)
ax.set_xticks(np.arange(.5,11.6,1),minor=True)
ax.set_yticks(np.arange(.5,9.6,1),minor=True)
ax.grid(which='minor',color='white',lw=1.4)
ax.tick_params(which='minor',length=0)
grid(ax)
fig.text(.042,.024,'冻结组从 60 秒起停突触学习。5 Hz 组沿用原冠军，每 10 拍开放一次匹配度。图 06 的正负号表示均值差方向，停速越低越好。',color='#486377',fontsize=11)
fig.savefig('figures/s15r6_self_estimation_eqbus.png',dpi=240,facecolor=fig.get_facecolor())
fig.savefig('tmp/preview.png',dpi=80,facecolor=fig.get_facecolor())
