import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
from audit import rows
from matplotlib.lines import Line2D
font='/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf'
fontManager.addfont(font)
plt.rcParams.update({'font.family':['DejaVu Sans','Noto Serif CJK SC'],'font.size':11,'axes.unicode_minus':False})
ink='#112C42';grey='#657788';grid='#DAE4EA';red='#B04532';teal='#007D76';blue='#2560A1'
f,axes=plt.subplots(2,3,figsize=(16,10),facecolor='#F6F8FB')
f.subplots_adjust(left=.065,right=.976,top=.797,bottom=.13,wspace=.235,hspace=.52)
f.text(.045,.933,'F2   |   20 ms 局部模型与在线价值评论家',color=ink,fontsize=24,weight='bold')
f.text(.045,.887,'开发集    /    双后膝与 mask 40 各 8 颗种子    /    同状态正负分叉    /    全部样本保留',color=grey,fontsize=13)
f.text(.962,.928,'关卡 1 止步',ha='right',color=red,fontsize=20,weight='bold')
f.text(.962,.885,'0.5 秒方向未通过  ·  盲种未开启',ha='right',color=red,fontsize=12)
seeds=rows('seed');times=rows('checkpoint')
fields=['rear','crawler'];labels=['双后膝','mask 40']
def val(field,key,t=0):
 return np.array([float(r[key]) for r in (times if t else seeds) if r['test']==field and (not t or int(r['time'])==t)])
def setup(ax,title,lims,threshold,marks):
 ax.set_facecolor('white')
 ax.set_title(title,loc='left',pad=13,fontsize=14,color=ink,weight='bold')
 ax.spines[:].set_visible(False)
 ax.set_ylim(lims);ax.set_yticks(marks)
 ax.grid(axis='y',color=grid,lw=.75)
 ax.tick_params(length=0,pad=7,colors=grey,labelsize=10)
 ax.set_axisbelow(True);ax.axhline(threshold,ls=(0,(4,3)),lw=1.1,color=red)
 ax.set_xticks([0,1],labels);ax.set_xlim(-.53,1.53)
def cloud(ax,key,x,color,t=0,offset=0,percent=False):
 a=val(fields[x],key,t)
 center=x+offset
 ax.scatter(center+np.linspace(-.067,.067,len(a)),a,color=color,s=29,alpha=.47,zorder=3,edgecolor='white',lw=.35)
 y=a.mean()
 ax.plot([center-.102,center+.102],[y,y],lw=3.4,color=color,zorder=4,solid_capstyle='round')
 fmt=f'{y:.1%}' if percent else f'{y:.3f}'
 ax.text(center,y+.035*np.ptp(ax.get_ylim()),fmt,fontsize=10,ha='center',color=color,weight='bold',zorder=6,
         bbox=dict(facecolor='white',edgecolor='none',pad=.35,alpha=.9))
for ax,key,title,level in zip(axes[0],['vel','all','V'],['A    躯干速度余弦','B    全状态余弦','C    未来 50 拍回报相关'],[.35,.5,.2]):
 setup(ax,title,(-.25,1.03),level,[-.2,0,.2,.4,.6,.8,1])
 for i in range(2):
  cloud(ax,key,i,teal,offset=0 if key=='V' else -.19)
  if key!='V':cloud(ax,key+'_shuf',i,grey,offset=.19)
 ax.text(.985,.025,f'门槛 > {level:.2f}',transform=ax.transAxes,ha='right',color=red,fontsize=10)
for j,tag in enumerate(['_r','_hit']):
 ax=axes[1,j]
 if j:setup(ax,'E    多步方向同号率',(.23,.82),.5,[.3,.4,.5,.6,.7,.8])
 else:setup(ax,'D    多步方向相关',(-.68,.84),0,[-.6,-.3,0,.3,.6])
 for i in range(2):
  for k,(method,c) in enumerate(zip(['grad','shuf','near'],[teal,grey,blue])):
   cloud(ax,method+tag,i,c,offset=(k-1)*.29,percent=j)
ax=axes[1,2];setup(ax,'F    纯梯度相关随时点变化',(-.36,.36),0,[-.3,-.15,0,.15,.3])
ax.set_xticks([0,1],['90 s','150 s']);ax.set_xlim(-.28,1.28)
for k,(field,marker,c) in enumerate(zip(fields,['o','s'],[ink,'#BF6B1A'])):
 y=[val(field,'grad_r',t).mean() for t in (90,150)]
 ax.plot([0,1],y,marker=marker,lw=2.2,color=c,label=labels[k],ms=7)
 for j,a in enumerate(y):
  ax.text(j,a+(.036 if a>0 else -.062),f'{a:+.3f}',ha='center',color=c,fontsize=11)
ax.legend(loc='upper center',ncol=2,frameon=False,fontsize=10)
f.legend([Line2D([0],[0],color=c,lw=4) for c in (teal,grey,blue,red)],
         ['待验模型','错列 J','近视投影','门槛或无信息基线'],frameon=False,ncol=4,loc='center left',bbox_to_anchor=(.038,.055),fontsize=11)
f.text(.97,.055,'A–E  圆点为每颗种子的均值，横线为场均值。F  为各时点场均值。',ha='right',va='center',color=grey,fontsize=11)
f.savefig('figures/f2_cerebellum_basal_ganglia.png',dpi=220)
f.savefig('tmp/preview.png',dpi=78)
