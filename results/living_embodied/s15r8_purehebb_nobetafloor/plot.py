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


from matplotlib.ticker import PercentFormatter, MaxNLocator
q=load("summary")
S=q["arms"]
names=list("ABCD")
phases=["birth","storm","pre","wake","adapt","repair"]
labels=["出生","风暴","伤前","唤醒","适应","修复"]
def values(k):
    return np.array([S[a][k] for a in names])
def window(a,k):
    return np.array([S[a]["phases"][p][k] for p in phases])
fig,axes=plt.subplots(2,3,figsize=(18,10.8))
fig.subplots_adjust(left=.068,right=.97,bottom=.127,top=.79,hspace=.52,wspace=.29)
fig.text(.05,.921,"固定锐度下，扰动组伤后增加探索，赫布组持续接近上限",fontsize=24)
fig.text(.05,.866,"S1.5-R8    /    75 代温室进化    ·    32 个配对种子 × 5 场    ·    四臂独立选冠",fontsize=12,color="#476579")
for i,label in enumerate(["A   扰动 · 动态","B   赫布 · 动态","C   扰动 · 固定","D   赫布 · 固定"]):
    fig.text(.533+.114*i,.867,"●  "+label,color=colors[i],fontsize=12)
def panel(i,title,ylabel):
    ax=axes.flat[i]
    ax.set_title("ABCDEF"[i]+"    "+title,loc='left',pad=15,fontsize=15)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d8e2e7',lw=.7)
    return ax
ax=panel(0,"群体探索强度的演化","均方根 σ")
with open("results/evolution.csv") as f:
    data=np.array([float(r["mean_sigma"]) for r in csv.DictReader(f)]).reshape(75,4,2)
for i,c in enumerate(colors):
    a=data[:,i,:]
    ax.plot(np.arange(1,76),a[:,0],color=c,ls="--",lw=1.25,alpha=.83)
    ax.plot(np.arange(1,76),a[:,1],color=c,lw=2)
ax.set(xlim=(1,75),xticks=[1,15,30,45,60,75],xlabel="代数  ·  虚线为重复 0，实线为重复 1",ylim=(0,.23))
for i,k,title,label,scale in [(1,"sigma_rms","损伤前后的探索","均方根 σ",1),(2,"sum_p2","路由集中度","Σp²  ·  越高越集中",1),(3,"abs_delta_w","每拍的突触改写量","平均 |Δw|  × 10⁴",1e4)]:
    ax=panel(i,title,label)
    for j,a in enumerate(names):
        ax.plot(labels,window(a,k)*scale,lw=2,marker=['o','s','^','D'][j],ms=5,color=colors[j])
    ax.set_ylim(bottom=0)
    ax.axvspan(2.5,4.5,alpha=.07,color=amber,lw=0)
    if i==1:ax.set_ylim(0,.23)
    if i==2:
        ax.axhline(.125,ls=':',color="#788a97")
        ax.text(5,.112,"均分 1/8",va='top',ha='right',fontsize=9)
ax=panel(4,"只读副本的任务表现","通过或命中比例")
for j,a in enumerate(names):
    y=[S[a][k] for k in ('waypoint_pass','Hex12_pass','hit6')]
    ax.bar(np.arange(3)+(j-1.5)*.2,y,width=.177,color=colors[j])
ax.set_xticks([0,1,2],["航点 · 五场","航点 · Hex12","六向召回"])
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax=panel(5,"伤后冻结与继续学习的对照","航点净进展  /  mm/s")
arms=["A","A-NoPlastic","D","D-NoPlastic"]
with open("results/paired_seeds.csv") as f:
    rows=list(csv.DictReader(f))
x=np.array([[float(r["waypoint_mm_s"]) for r in rows if r["arm"]==a] for a in arms])
for j in (0,2):
    c=colors[0 if j==0 else 3]
    pos=[j,j+.78]
    ax.plot(pos,x[j:j+2],lw=.75,alpha=.19,color=c)
    ax.plot(pos,x[j:j+2].mean(1),lw=3,marker='o',color=c,ms=7)
ax.set_xticks([0,.78,2,2.78],["A","A 冻结","D","D 冻结"])
ax.set_xlabel("细线为配对种子，粗线为均值")
fig.text(.05,.044,"动态组保留动态 β 和 σ 下界，固定组共享静态 β 且无保底。浅色区为损伤期，六窗口等距排列。冻结组从 60 秒起固定突触和估值权重。",fontsize=11,color="#476579")
fig.savefig("figures/s15r8_purehebb_nobetafloor.png",dpi=240,facecolor="white")
fig.savefig("tmp/preview.png",dpi=77,facecolor="white")
