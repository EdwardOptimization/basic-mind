from evaluate_gate import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager as fm,pyplot as plt
font='/mnt/c/Windows/Fonts/msyh.ttc'
fm.fontManager.addfont(font)
fm.fontManager.addfont('/mnt/c/Windows/Fonts/msyhbd.ttc')
navy='#163049';slate='#516a80';red='#c34630';teal='#008079';gold='#da8f2d'
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,
'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ccd8df',
'axes.labelcolor':slate,'xtick.color':slate,'ytick.color':slate,'axes.unicode_minus':False,
'axes.axisbelow':True,'axes.titlecolor':navy,'text.color':navy,'xtick.major.size':0,'ytick.major.size':0})
g=json.loads(Path('results/gate.json').read_text())
rows=list(g['bodies'].values())
names=['Quad8','Crawler6','球 16','圆角方块 20']
pos=np.arange(4)
fig,axs=plt.subplots(2,3,figsize=(16,9))
fig.subplots_adjust(left=.056,right=.975,bottom=.135,top=.808,wspace=.28,hspace=.54)
fig.text(.053,.929,'B2    /    统一身体 DNA 的训练前检验',size=23,weight='bold',color=navy)
fig.text(.055,.875,'288 B     ·     四个训练体     ·     原生 FP64 每体 16 份初始基因 × 2 个世界     ·     同一意图与噪声配对',size=12,color=slate)
fig.text(.97,.931,'Gate 0   未通过',color=red,ha='right',weight='bold',size=19)
fig.text(.97,.876,'0 代演化   /   盲测封存',ha='right',color=slate,size=12)
A,B,D,E,F,G=axs.flat
for i,(ax,title) in enumerate(zip(axs.flat,['前向相关均低于门槛','切断后相对假切断的惊奇增量','惊奇增量为正的配对数','切断与保留通道的权重变化','同一基因的跨域表现','500 拍动作最大绝对误差'])):
 ax.set_title('ABCDEF'[i]+'   '+title,loc='left',fontsize=13,pad=15,weight='bold')
 ax.grid(axis='y',color='#e0e8ed',lw=.8)
 if i<4:ax.set_xticks(pos,names);ax.set_xlim(-.55,3.55)
r=np.array([t['fwd_r'] for t in rows])
A.bar(pos,r,width=.55,color=navy)
A.scatter(pos,[t['gpu_B_r'] for t in rows],color=gold,zorder=4,label='GPU 中位数',s=50)
A.axhline(.25,ls='--',color=red)
A.set_ylim(0,.335);A.legend(frameon=False,loc='upper left',fontsize=10)
A.text(3.48,.26,'门槛 0.25',color=red,ha='right',size=10)
for i,x in enumerate(r):A.text(i,x/2,f'{x:.3f}',ha='center',va='center',color='white',size=10)
for ax,key,lim,base in [(B,'paired',(-.045,.245),0),(D,'positive',(0,32),16)]:
 y=[a[key] for a in rows]
 ax.bar(pos,y,width=.55,color=[teal]*3+[red])
 ax.axhline(base,ls='--',color=slate,zorder=1)
 ax.set_ylim(*lim)
 for i,x in enumerate(y):
    ax.text(i,x+(.008 if ax==B else 1.9),f'{x:+.4f}' if ax==B else f'{x}/32',ha='center',color=red if i==3 else navy)
B.set_ylabel('配对差中位数')
D.set_yticks([0,8,16,24,32])
K=[]
for i,b in enumerate(train):
 z=unpack(f'raw/{b}_native.npz')['m8']
 for dx,col,k,l in [(-.17,navy,24,'切断通道'),(.17,gold,26,'保留通道')]:
    E.bar(i+dx,np.median(z[...,k+1]-z[...,k]),width=.32,color=col,label=l if i==0 else None)
 K.append(unpack(f'raw/{b}_batch192.npz')['x'][:,0].reshape(2,3,192,2).mean((1,3)))
E.axhline(0,color=slate,lw=.8);E.set_ylim(-.10,.225);E.set_ylabel('30 秒前向权重范数变化中位数')
E.legend(loc='upper left',fontsize=9,frameon=False)
for i,col in enumerate([navy,teal]):
 l=(K[0][i]+K[1][i])/2;h=(K[2][i]+K[3][i])/2
 F.scatter(l,h,label='AB'[i]+'   '+str(g['samples']['joint_mean'][i])+'/192',s=15,alpha=.65,color=col,edgecolors='none')
F.axvline(.02,color=red,ls='--',lw=1);F.axhline(.02,color=red,ls='--',lw=1)
F.set_ylim(-.023,.053);F.legend(loc='upper left',frameon=False,ncol=2,fontsize=9);F.set_ylabel('手部平均 K');F.set_xlabel('腿部平均 K（m/s）')
G.set_xticks([0,1],[names[0],names[3]])
G.bar([0,1],[1e6*a['parity'] for a in g['parity'].values()],width=.5,color=teal)
G.axhline(10,color=red,ls='--');G.set_ylim(0,12)
G.set_ylabel('动作差（百万分之一）')
for i,v in enumerate(g['parity'].values()):G.text(i,1e6*v['parity']-.9,f"{1e6*v['parity']:.3f}",color='white',ha='center')
fig.text(.055,.037,'A   柱为原生中位数，圆点为 GPU 复测。     B–D   保持意图不变，切断一肢或一指。     E   每点汇总两世界及三次 GPU 批内重复，虚线为 0.02。',size=11,color=slate)
fig.savefig('figures/s3_body_b2_unified_legs_hands.png',dpi=225)
fig.savefig('.cache/preview.png',dpi=85)
