from stats import *
from sealed import bodies
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
for path in ['msyh.ttc','msyhbd.ttc']:fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+path)
ink='#152e43';muted='#506a7c';line='#dfE8eb';navy='#405e99';teal='#008675';warn='#bf562d'
mpl.rcParams.update({'font.family':fm.FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc').get_name(),
 'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':line,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.unicode_minus':False,
 'axes.axisbelow':True,'axes.titlecolor':ink,'text.color':ink,'xtick.major.size':0,'ytick.major.size':0})
fig,axs=plt.subplots(2,3,figsize=(17.5,10))
fig.subplots_adjust(left=.062,right=.976,bottom=.133,top=.803,wspace=.34,hspace=.58)
def text(x,y,s,size,c=ink,**kw):fig.text(x,y,s,fontsize=size,color=c,**kw)
text(.055,.923,'统一身体 DNA     /     六份冻结冠军的跨形态盲测',23,weight='bold')
text(.056,.869,'288 B     ·     三种腿部构型与五种手物组合     ·     三个独立演化种子     ·     每份冠军在腿部 32 个、手部 16 个配对世界中评估',12,muted)
text(.963,.931,'B2b    /    原生 FP64',16,ha='right',weight='bold')
text(.81,.868,'●  A   脊髓',12,navy,ha='right')
text(.962,.868,'●  B   脊髓 + 镜像',12,teal,ha='right')
A,B,C,D,E,F=axs.flat
for ax,title in zip(axs.flat,['A    种群平均适应度','B    六向平衡速度  ·  mm/s','C    手部十四向匹配分','D    断肢恢复差分  ·  mm/s','E    断腱恢复差分','F    B 臂镜像相关  ·  中位数']):
 ax.set_title(title,loc='left',fontsize=13.5,weight='bold',pad=14)
 ax.grid(axis='y' if ax!=F else 'x',color=line,lw=.85)
y=np.array([synergy(unpack('raw/g%02d.npz'%i)['s']).mean(1) for i in range(1,76)])
x=np.arange(1,76)
for c,m in [(navy,0),(teal,3)]:
 z=y[:,m:m+3]
 A.fill_between(x,z.min(1),z.max(1),color=c,alpha=.15,lw=0)
 A.plot(x,z.mean(1),color=c,lw=1.9)
A.axvline(25.5,ls='--',color=muted,lw=1);A.text(27,.94,'开放全部参数',transform=A.get_xaxis_transform(),va='top',color=muted)
A.set(xticks=[1,15,25,40,55,75],xlim=(1,75),xlabel='代数    /    阴影为三种子范围')
labels=['四足 8','爬行 6','六足 12','球 16','方块 20','球 24','方块 24','异形 24']
data=[readout(unpack(f'raw/exam_{name}.npz'),n) for name,n in bodies.items()]
for ax,ids,k,scale in [(B,range(3),'K',1000),(C,range(3,8),'K',1),(D,range(3),'DiD',1000),(E,range(3,8),'DiD',1)]:
 xx=np.arange(len(ids))
 for c,m,shift in [(navy,0,-.183),(teal,3,.183)]:
    q=np.array([data[j][0][k][m:m+3].mean(1)*scale for j in ids])
    ax.bar(xx+shift,q.mean(1),width=.335,color=c,alpha=.87)
    for a,b in zip(xx+shift,q):
        ax.scatter(a+np.array([-.064,0,.064]),b,s=24,color=c,edgecolor='white',linewidth=.8,zorder=5)
 ax.axhline(0,lw=.9,c=muted)
 ax.set_xticks(xx,[labels[i] for i in ids],fontsize=10)
 for i,tick in zip(ids,ax.get_xticklabels()):
    if i in [2,5,6,7]:tick.set_color(warn)
 ax.margins(y=.12)
for key,c,delta,label in [('fwd',teal,-.16,'前向'),('inv',navy,.16,'逆向')]:
 values=[np.median(s[key]) for a,s in data]
 F.barh(np.arange(8)+delta,values,height=.29,color=c,label=label)
F.set_yticks(np.arange(8),labels,fontsize=9.4);F.invert_yaxis()
F.axvline(0,lw=.9,color=muted);F.legend(loc='upper right',bbox_to_anchor=(1.02,1.177),ncols=2,frameon=False,handlelength=1,fontsize=9,columnspacing=1)
text(.055,.063,'B 至 E 的柱为跨种子均值，白边点为各冠军均值。恢复差分 = 可塑组的后段减前段，再减冻结学习组的同一变化。相关性不等同于损伤识别。',11,muted)
text(.055,.029,'橙色名称表示训练未见形态或物体。方块为圆角方块，异形为 90 g 未见长方块。腿与手使用不同量纲。',10.5,warn)
fig.savefig('figures/s3_body_b2b_unified_legs_hands.png',dpi=220)
fig.savefig('.cache/preview.png',dpi=80)
