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
fig,axes=plt.subplots(2,3,figsize=(17.6,10.6))
fig.subplots_adjust(left=.063,right=.974,bottom=.119,top=.815,hspace=.55,wspace=.27)
fig.text(.05,.935,"软路由加收 ATP 成本后，放电减弱，路由更分散",fontsize=24,weight="normal")
fig.text(.05,.887,"S1.5-R7    /    SelfEst-EqBus    ·    280 B    /    四臂独立选冠    /    32 个配对种子 × 5 个逆境场",fontsize=13,color="#476579")
for i,label in enumerate(["A  硬路由","B  硬路由 + ATP","C  软路由","D  软路由 + ATP"]):
    fig.text(.565+.108*i,.891,"●  "+label,color=colors[i],fontsize=12,weight="normal")
def panel(i,title,ylabel):
    ax=axes.flat[i]
    ax.set_title("ABCDEF"[i]+"    "+title,loc='left',pad=15,fontsize=15,weight="normal")
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d8e2e7',lw=.7)
    return ax
ax=panel(0,"温室训练中的运行成本","平均 ATP / 拍")
with open("results/evolution.csv") as f:
    data=np.array([float(r["ATP"]) for r in csv.DictReader(f)]).reshape(75,4,2)
for i,c in enumerate(colors):
    a=data[:,i,:]
    ax.fill_between(np.arange(1,76),a.min(1),a.max(1),color=c,alpha=.08,lw=0)
    ax.plot(np.arange(1,76),a.mean(1),color=c,lw=2)
ax.set(xlim=(1,75),xticks=[1,15,30,45,60,75],xlabel="代数  ·  阴影为两重复范围")
ax=panel(1,"全生命能耗分解","平均 ATP / 拍")
bottom=np.zeros(4)
for k,w,c,label in [('atp_col',1,'#437696','放电'),('atp_remodel',150,'#51af9e','改写 ×150'),('atp_dither',4,'#e5ac58','探索及做功 ×4')]:
    y=w*values(k)
    ax.bar(names,y,width=.6,bottom=bottom,color=c,label=label)
    bottom+=y
for j,v in enumerate(bottom):
    ax.text(j,v+.022*max(bottom),f"{v:.3f}",ha="center",fontsize=11)
ax.set_ylim(0,max(bottom)*1.3)
ax.legend(ncol=3,fontsize=9,loc="upper center",columnspacing=1,handlelength=1)
for i,k,title,label,scale in [(2,"sum_p2","路由集中度","Σp²  ·  越高越集中",1),(3,"atp_remodel","单突触实际改写","每拍平均 |Δw|  × 10⁴",1e4),(4,"sigma2","探索方差","每拍 σ²  × 10³",1000)]:
    ax=panel(i,title,label)
    for j,a in enumerate(names):
        ax.plot(labels,window(a,k)*scale,lw=2,marker=['o','s','^','D'][j],ms=5,color=colors[j])
    ax.set_ylim(bottom=0)
    ax.axvspan(2.5,4.5,alpha=.06,color=amber,lw=0)
    if i==2:
        ax.axhline(.125,ls=':',color="#788a97")
        ax.text(5,.112,"均分 1/8",va='top',ha='right',fontsize=9)
ax=panel(5,"只读副本的任务表现","通过或命中比例")
for j,a in enumerate(names):
    y=[S[a][k] for k in ('waypoint_pass','Hex12_pass','hit6')]
    ax.bar(np.arange(3)+(j-1.5)*.2,y,width=.177,color=colors[j])
for j in (0,1): ax.text(j+.30,.008,"0%",ha="center",color=colors[3],fontsize=10)
ax.set_xticks([0,1,2],["航点 · 五场","航点 · Hex12","六向召回"])
ax.yaxis.set_major_formatter(PercentFormatter(1))
fig.text(.05,.040,"硬路由保留 Top-2，软路由使用八柱 softmax。阶段按时间顺序等距排布，浅色区为损伤期。全生命均值包含 40–50 s。",fontsize=11,color="#476579")
fig.savefig("figures/s15r7_runtime_atp_softroute.png",dpi=240,facecolor="white")
fig.savefig("tmp/preview.png",dpi=70,facecolor="white")
