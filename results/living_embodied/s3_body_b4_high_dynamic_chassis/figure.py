import csv,numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
for f in ('msyh.ttc','msyhbd.ttc'):fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+f)
ink='#132944';grey='#48627a';colors=['#be5321','#007d79']
mpl.rcParams.update({'font.family':fm.FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc').get_name(),
 'font.size':11,'text.color':ink,'axes.titlecolor':ink,'xtick.color':grey,'ytick.color':grey,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#afbdc8','axes.unicode_minus':False,'xtick.major.size':0,'ytick.major.size':0})
rows=list(csv.DictReader(open('results/summary.csv')))
names=['quad','crawler','hex'];tags=['Quad8','Crawler6','Hex12']
def col(k,arm):
 return np.array([[float(r[k]) for r in rows if r['arm']==arm and r['body']==b and r['seed']!='all'] for b in names])
fig,ax=plt.subplots(2,3,figsize=(16.6,10.5))
fig.subplots_adjust(left=.055,right=.98,top=.808,bottom=.135,hspace=.55,wspace=.24)
fig.text(.054,.941,'B4   |   320 字节身体控制器的运动与恢复',fontsize=23,weight='bold')
fig.text(.055,.893,'六条进化线  /  每线 100 代  /  每种身体 32 个配对盲测世界  /  Hex12 未参与训练和选优',fontsize=13,color=grey)
fig.legend([Line2D([],[],color=c,lw=2,marker=m,ms=7) for c,m in zip(colors,'so')],['A   脊髓三因子','B   双向镜像'],frameon=False,loc='upper right',bbox_to_anchor=(.985,.967),ncol=2,fontsize=13)
def title(a,text):
 a.set_title(text,loc='left',pad=14,fontsize=13,weight='bold')
 a.grid(axis='y',color='#dbe4ec',lw=.8);a.set_axisbelow(True)
 a.tick_params(pad=7);a.yaxis.set_major_locator(MaxNLocator(5))
def group(a,keys,text,labels,ref=False):
 title(a,text)
 xx=np.arange(len(labels))
 for i,arm in enumerate('AB'):
    v=np.vstack([col(k,arm) for k in keys])
    m=v.mean(1);pos=xx+(i-.5)*.36
    a.bar(pos,m,.32,color=colors[i],alpha=.88,zorder=2)
    for j in range(3):
        a.scatter(pos+(j-1)*.055,v[:,j],s=14,facecolor='white',edgecolor=colors[i],lw=.9,zorder=3)
 if ref:
    a.scatter(xx,[26.4,25,23.8],marker='_',s=260,color=ink,lw=2.3,zorder=4)
 a.axhline(0,color='#8798aa',lw=.9);a.set_xticks(xx,labels,fontsize=10)
 a.margins(y=.15)
a=ax[0,0];title(a,'A    训练群体平均 K（mm/s）')
v=np.array([np.load(f'raw/g{g:02d}.npz')['metrics'][:,0] for g in range(1,101)]).reshape(100,2,3)*1000
for i,c in enumerate(colors):
 a.plot(np.arange(1,101),v[:,i].mean(-1),color=c,lw=1.55)
a.set_xticks([1,26,50,75,100],['1','26','50','75','100 代']);a.set_xlim(1,100);a.set_ylim(bottom=0)
a.axvline(26,ls='--',color=grey,lw=1);a.text(28,4,'细胞解冻',color=grey,fontsize=10)
group(ax[0,1],['K'],'B    完整六向平衡速度 K（mm/s）',tags,True)
group(ax[0,2],['stop'],'C    停步残余 RMS（mm/s，越低越好）',tags)
group(ax[1,0],['drop','lift'],'D    蹲低与峰值抬升（mm）',['蹲 8','蹲 6','蹲 12','跃 8','跃 6','跃 12'])
group(ax[1,1],['inj_DiD','re_DiD'],'E    断肢与接回的学习净增益（mm/s）',['断 8','断 6','断 12','接 8','接 6','接 12'])
group(ax[1,2],['heavy','slope'],'F    重载与斜坡的平衡速度 K（mm/s）',['重 8','重 6','重 12','坡 8','坡 6','坡 12'])
fig.text(.055,.055,'柱为三名冠军的均值，白点为单冠军均值。B 图深色横线为 B3b 镜像臂历史值。D–F 图数字表示自由度。',color=grey)
fig.text(.055,.023,'抬升按相对出生高度计，需直立落地。学习净增益为同一阶段可塑组和冻结组各自后半程减前半程的差。',color=grey)
fig.savefig('figures/s3_body_b4_high_dynamic_chassis.png',dpi=220)
