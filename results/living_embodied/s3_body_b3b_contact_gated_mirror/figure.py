import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from trajectory import curves
import numpy as np,csv
for f in ('msyh.ttc','msyhbd.ttc'):fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+f)
ink='#112d44';teal='#007970';orange='#b65a2a';grey='#506781';pale='#dde6ec'
mpl.rcParams.update({'font.family':fm.FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc').get_name(),
 'font.size':10,'text.color':ink,'axes.titlecolor':ink,'xtick.color':grey,'ytick.color':grey,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False,'axes.labelcolor':grey})
rows=[r for r in csv.DictReader(open('results/summary.csv')) if r['seed']=='all']
def vals(k):return np.array([float(r[k] or 'nan') for r in rows]).reshape(-1,2)
labs=['Quad8','Crawler6','Hex12','球 16','圆角块 20','球 24','圆角块 24','异形块 24']
fig,axs=plt.subplots(2,3,figsize=(16.8,9.7))
fig.subplots_adjust(left=.067,right=.976,top=.784,bottom=.153,wspace=.395,hspace=.61)
fig.text(.043,.925,'镜像提高了球体转动得分，五种手部条件均未通过全向考验',size=22,weight='bold')
fig.text(.043,.872,'B3b    /    同一套 304 B 遗传编码    ·    6 条演化线 × 100 代    ·    原生 FP64 盲考    ·    19 项全局 Holm 校正',size=12,color=grey)
fig.legend([Line2D([],[],color=c,lw=2,marker=m,ms=7) for c,m in [(orange,'s'),(teal,'o')]],['A   关闭镜像','B   开启镜像'],frameon=False,loc='upper right',bbox_to_anchor=(.98,.944),ncol=2,fontsize=12)
fig.add_artist(Line2D([.042,.976],[.844,.844],transform=fig.transFigure,color=pale))
titles=['A    群体平均适应度','B    行走平衡分   /   标称与重载','C    手部 14 向均分','D    B 臂手部六向分数   /   × 1000','E    断驱后适应差值   /   DiD × 1000','F    B 臂镜像相关系数   /   中位数']
for a,title in zip(axs.flat,titles):
 a.set_title(title,loc='left',pad=16,fontsize=13,weight='bold')
 a.set_axisbelow(True)
 a.grid(axis='x',color=pale,lw=.75)
def pair(a,x,labels,colors=(orange,teal)):
 y=np.arange(len(x))
 a.axvline(0,c='#91a6b3',lw=.8)
 a.hlines(y,*x.T,color='#a7bac5',lw=2)
 for v,c,m in zip(x.T,colors,['s','o']):a.scatter(v,y,s=47,color=c,marker=m,edgecolors='white',lw=.65,zorder=3)
 a.set_yticks(y,labels);a.set_ylim(len(y)-.48,-.52)
def note(a,t):a.text(0,-.235,t,transform=a.transAxes,fontsize=10,color=grey)
a,b,c,d,e,f=axs.flat
g=np.arange(1,101);x=curves()[:,:,0].reshape(100,2,3).mean(-1)
a.grid(False);a.grid(axis='y',color=pale)
for y,col in zip(x.T,[orange,teal]):
 a.plot(g,y,c=col,alpha=.33,lw=1)
 a.plot(g[4:],np.convolve(y,np.ones(5)/5,'valid'),c=col,lw=2.3)
a.set(xlim=(1,100),xticks=[1,26,50,75,100],ylim=(0,.34))
a.axvline(26,ls='--',lw=1,color=grey);a.text(29,.302,'第 26 代解冻',color=grey)
note(a,'横轴为代数，粗线为近 5 代均值。')
pair(b,np.vstack([vals('K')[:3],vals('heavy')[:3]]),labs[:3]+[t+' ×2.5' for t in labs[:3]])
b.set_xlim(.017,.032);b.axhline(2.5,c=pale);b.set_xticks([.018,.022,.026,.030])
note(b,'重载将躯干质量与惯量放大至 2.5 倍。')
pair(c,vals('K')[3:],[v+(' *' if i in [0,2] else '') for i,v in enumerate(labs[3:])])
c.set_xlim(-.012,.12);c.set_xticks([0,.025,.05,.075,.10])
note(c,'* 两个球体的校正后 p 均为 0.00116。')
m=np.stack([vals(k)[3:,1] for k in ['Xp','Xm','Yp','Ym','Zp','Zm']],axis=1)*1000
d.grid(False)
d.imshow(m,aspect='auto',cmap=LinearSegmentedColormap.from_list('b3b',['#f2baa0','#f4f7f8',teal]),norm=TwoSlopeNorm(0,-30,420))
d.set_yticks(range(5),labs[3:]);d.set_xticks(range(6),['+X','-X','+Y','-Y','+Z','-Z'])
for (i,j),v in np.ndenumerate(m):d.text(j,i,str(round(v)),ha='center',va='center',color='white' if v>230 else ink)
note(d,'球体得分集中于 Z 轴。两种圆角块翻面率均为零。')
pair(e,vals('DiD')*1000,labs);e.set_xlim(-2,11)
note(e,'可塑组的晚期减早期变化，再减冻结组的变化。')
pair(f,np.c_[vals('inv_median')[:,1],vals('fwd_median')[:,1]],labs,('#7164a0','#2776a7'));f.set_xlim(.02,.16)
note(f,'紫色方块为逆模型，蓝色圆点为前向模型。')
fig.add_artist(Line2D([.042,.976],[.07,.07],transform=fig.transFigure,color=pale))
fig.text(.043,.031,'每臂 3 个演化种子，腿部 32 个、手部 16 个配对世界。数字为自由度。B、C、E 展示均值，连线连接同一条件下的两臂。',color=grey,fontsize=11)
fig.savefig('figures/s3_body_b3b_contact_gated_mirror.png',dpi=240)
fig.savefig('.cache/preview.png',dpi=82)
