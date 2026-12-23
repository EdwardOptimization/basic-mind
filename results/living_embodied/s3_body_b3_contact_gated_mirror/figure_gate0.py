from pathlib import Path
import json,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
for f in ('msyh.ttc','msyhbd.ttc'):fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+f)
ink='#122f42';teal='#057d77';red='#c64732';blue='#4679ac';grey='#597184'
mpl.rcParams.update({'font.family':fm.FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc').get_name(),
 'font.size':10,'text.color':ink,'axes.titlecolor':ink,'xtick.color':grey,'ytick.color':grey,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False})
r=json.loads(Path('results/gate_failed.json').read_text())
b=list(r['bodies'].values())
fig,axs=plt.subplots(2,3,figsize=(15,8.6))
fig.subplots_adjust(left=.065,right=.977,top=.79,bottom=.15,wspace=.3,hspace=.56)
fig.text(.055,.925,'B3   /   Hand20 圆角方块的前向预测未达训练门槛',size=21,weight='bold')
fig.text(.055,.867,'第 0 代    ·    304 B 共享遗传程序    ·    4 个训练体    ·    已停止，未演化、未解封',size=13,color=grey)
fig.text(.95,.927,'GATE 0   /   FAIL',ha='right',color=red,size=15,weight='bold')
titles=['A    原生门测 · 前向相关中位数','B    扩至 384 个候选 · 前向相关','C    Hand20 · 原生相关分布','D    两个世界均超过 0.05 的候选','E    两域得分为正的候选数','F    四体合批耗时（秒）']
for ax,title in zip(axs.flat,titles):
 ax.set_title(title,loc='left',pad=14,fontsize=12,weight='bold')
 ax.grid(axis='y',color='#e3e9ee');ax.set_axisbelow(True)
labels=['Quad8','Crawler6','球 16','方块 20']
x=np.arange(4)
def bars(ax,k,fmt,top):
 v=[i[k] for i in b]
 rect=ax.bar(x,v,.58,color=[teal]*3+[red if k!='seconds' else teal])
 ax.set_xticks(x,labels);ax.set_ylim(0,top)
 ax.bar_label(rect,fmt=fmt,padding=4,fontsize=10)
a,c,h,d,e,f=axs.flat
bars(a,'fwd_r','%.4f',.27)
for ax in [a,c]:ax.axhline(.05,ls='--',color=red,lw=1)
for k,col,off,label in [('full_native',teal,-.16,'原生'),('full_gpu',blue,.16,'GPU')]:
 c.bar(x+off,[i[k] for i in b],.31,color=col,label=label)
c.set_xticks(x,labels);c.set_ylim(0,.31);c.legend(frameon=False,ncol=2,loc='upper right')
v=np.load('raw/RoundedCube20_prefix.npz')['x'][...,16].ravel()
h.hist(v,bins=32,color=blue,edgecolor='white')
h.axvline(.05,ls='--',color=red,label='门槛 0.05')
h.axvline(np.median(v),color=ink,label='中位数 %.4f'%np.median(v))
h.legend(frameon=False,fontsize=9)
bars(d,'both_worlds','%d',400)
for i,color in enumerate((blue,teal)):
 rect=e.bar(np.arange(2)+.33*(i-.5),np.array(r['positive_S'])[:,i],.31,label='AB'[i],color=color)
 e.bar_label(rect,padding=3)
e.set_xticks([0,1],['腿','手']);e.set_ylim(0,470);e.legend(ncol=2,frameon=False,loc='upper center')
bars(f,'seconds','%.2f',12)
fig.text(.055,.068,'A 取 16 份 B 样本 × 2 个世界。B–D 扩大样本只作复查。虚线为前向相关门槛。E 每臂 384 份。F 含六线，100 代加 10%% 裕量估计 %.2f 分钟。'%r['minutes'],color=grey,size=10)
fig.savefig('figures/gate0.png',dpi=210)
fig.savefig('.cache/preview.png',dpi=80)
