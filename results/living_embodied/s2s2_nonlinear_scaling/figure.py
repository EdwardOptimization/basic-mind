import runtime
import csv,numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter,MaxNLocator
font_manager.fontManager.addfont(str(runtime.ROOT.parent/'s2i2_localgate_powergrow/tmp/droid.ttf'))
ink='#132d41'
muted='#516777'
colors=['#8395a5','#af6d2b','#3f68bd','#007b6b']
red='#bf4850'
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'font.size':11,'lines.solid_capstyle':'round','legend.fontsize':10,'legend.frameon':False})
def rows(file):return list(csv.DictReader(open('results/'+file+'.csv')))
ev=rows('evolution')
su={(r['scope'],r['variant']):r for r in rows('summary')}
tr=rows('trajectories')
st=rows('stability')
caps=[0,4,8,16,32,64]
x=np.arange(6)
def curve(ax,arm,key,scope,color,label,i=0,band=False):
    def vals(k):return np.array([float(su[scope,arm+str(m)][k]) for m in caps[i:]])
    y=vals(key)
    ax.plot(x[i:],y,color=color,marker='o',lw=2.2,ms=5,label=label)
    if band:
        se=vals(key+'_se')
        ax.fill_between(x[i:],y-se,y+se,color=color,alpha=.11)
fig,axs=plt.subplots(2,3,figsize=(18,10.8))
fig.subplots_adjust(left=.065,right=.975,bottom=.115,top=.805,hspace=.52,wspace=.27)
fig.text(.048,.925,'S2-S2   /   D 臂在 32 柱达到最高纯读 K，64 柱未继续提高',fontsize=24,weight='bold')
fig.text(.05,.87,'256 B 冻结遗传程序    ·    训练上限 24 柱    ·    36 态核心流    ·    32 个配对种子，三种身体等权    ·    阴影为均值 ± 1 SE',fontsize=13,color=muted)
titles=['训练群体的正立率','D 臂实际招募轨迹','四臂纯读 K','D 臂全程与纯读正立率','D 臂正立拍与全拍得分','D 臂迁移与新方向']
for j,ax in enumerate(axs.flat):
    ax.set_title('ABCDEF'[j]+'    '+titles[j],loc='left',fontsize=15,pad=12,fontweight='bold')
    ax.grid(axis='y',color='#dfe7eb',lw=.85)
    ax.tick_params(length=0,pad=6)
    if j>=2:ax.set_xticks(x,caps);ax.set_xlabel('容量 M',labelpad=6)
    if j in [0,3]:
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_ylim((.4 if j==0 else 0),1.03)
        ax.axhline(.9,color=red,ls='--',lw=1)
    if j in [2,4,5]:ax.axhline(0,color=muted,lw=.7)
a,b,c,d,e,f=axs.flat
for i,arm in enumerate('ABCD'):
    y=np.array([float(t['U']) for t in ev if t['arm']==arm]).reshape(100,2).mean(1)
    a.plot(range(1,101),y,color=colors[i],lw=1.9,label=arm)
    curve(c,arm,'K_read_signed','all',colors[i],arm,int(i<2),True)
a.set_xlabel('进化代数')
a.legend(ncol=4,loc='lower right',columnspacing=1)
c.legend(ncol=4,loc='upper left',columnspacing=1,handlelength=1.4)
c.set_ylim(-.005,.076)
for m,col in zip(caps[1:],['#b9c8d1','#8095a4',colors[1],colors[3],colors[2]]):
    z=[t for t in tr if t['variant']=='D'+str(m)]
    y=np.mean(np.array([float(t['active']) for t in z]).reshape(3,-1),axis=0)
    t=[float(r['seconds']) for r in z[:108]]
    b.plot([0]+t,[0]+list(y),color=col,lw=2.1)
    b.text(492,m,str(m),va='center',color=col,fontsize=9)
b.set_xlim(0,535);b.set_ylim(0,70);b.set_xlabel('生命时间（秒）')
for k in [135,270,342]:b.axvline(k,ls=':',color=muted,lw=.9)
b.set_xticks([0,135,270,342,486])
for key,col,label in [('U',colors[3],'全程'),('U_read',colors[2],'纯读')]:curve(d,'D',key,'all',col,label)
d.legend(ncol=2,loc='lower right')
curve(e,'D','K_read_signed','all',colors[3],'纯读 K',band=True)
e.plot(x,[float(t['K_given_upright']) for t in st],ls='--',marker='s',color=colors[1],label='仅正立拍',lw=2)
e.set_ylim(-.004,.062)
e.legend(loc='upper left',ncol=2)
for scope,col,label in [('transfer',colors[2],'Hex12'),('new_physics',colors[1],'R3'),('novel',colors[3],'新方向')]:
    curve(f,'D','K_read_signed',scope,col,label,band=True)
f.set_ylim(-.005,.065)
f.legend(loc='upper left',ncol=3,columnspacing=1,handlelength=1.3)
fig.text(.05,.035,'A  Flat-Global       B  Flat-Local       C  TrunkRes-Global       D  TrunkRes-Local          |          红虚线为 90% 正立门槛。仅正立拍为事后描述，正式 K 将倒地拍计零。',color=muted,fontsize=11.5)
fig.savefig('figures/s2s2_nonlinear_scaling.png',dpi=240)
