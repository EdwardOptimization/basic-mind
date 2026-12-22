"""Publication panels. Requires the locally cached WenQuanYi Zen Hei font."""
import runtime
import json,csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from pipeline import arms,fields
font='cache/font/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
fm.fontManager.addfont(font)
ink='#152f44'
muted='#536b7a'
colors=['#3663ab','#008872','#de7d25','#a74677']
mpl.rcParams.update({'font.family':['DejaVu Sans',fm.FontProperties(fname=font).get_name()],
 'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,
 'axes.titlecolor':ink,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#bdcdd6','axes.axisbelow':True,'axes.unicode_minus':False,
 'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False})
def read(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
s=json.load(open('results/summary.json'))
z=s['groups']
evo=read('evolution')
windows=read('atp_xray')
by=read('by_arena')
fig=plt.figure(figsize=(18,16),facecolor='#ffffff')
fig.text(.055,.966,'基础代谢与稀疏反馈',fontsize=25,weight='bold')
fig.text(.055,.938,'S1.5-R9    /    252 B 共享控制器     ·     75 代独立选育     ·     32 个配对种子     ·     5 个对抗场地',fontsize=12,color=muted)
for i,t in enumerate(['A   密集','B   密集 + ATP','C   稀疏','D   稀疏 + ATP']):
    fig.text(.55+.109*i,.965,t,color=colors[i],fontsize=13,weight='bold')
fig.text(.55,.938,'颜色表示训练臂    /    密集 50 Hz，稀疏 5 Hz    /    * 表示 60 秒起停塑',fontsize=11,color=muted)
def panel(i,title):
    x=.055+.484*(i%2)
    y=.893-.288*(i//2)
    fig.text(x,y,'ABCDEF'[i],color='white',fontsize=13,weight='bold',
             bbox=dict(boxstyle='round,pad=.28',fc=ink,ec='none'))
    fig.text(x+.026,y,title,fontsize=15,weight='bold')
    def ax(l,b,w,h):
        a=fig.add_axes([x+.42*l,y-.247+.214*b,.42*w,.214*h])
        a.grid(axis='y',color='#e4ebef',lw=.7)
        return a
    return ax
panelA=panel(0,'健康温室中的种群均值')
for j,(key,name) in enumerate([('K','能力 K'),('ATP_active','活动 ATP'),('K_per_ATP','K / 总 ATP')]):
    ax=panelA(.075,.70-.33*j,.915,.245)
    for a,c in zip('ABCD',colors):
        y=np.array([float(r[key]) for r in evo if r['arm']==a]).reshape(75,2)
        ax.fill_between(np.arange(1,76),y.min(1),y.max(1),color=c,alpha=.065,lw=0)
        ax.plot(np.arange(1,76),y.mean(1),color=c,lw=2)
    ax.set_ylabel(name)
    ax.set_xlim(1,75);ax.set_xticks([1,15,30,45,60,75])
    if j!=2:ax.set_xticklabels([])
    else:ax.set_xlabel('代数   /   浅色区间为两次重复的范围')
panelB=panel(1,'航点通过率与未见形态迁移')
for i in range(2):
    ax=panelB(.06+.49*i,.14,.445,.775)
    names=arms[i*6:i*6+6]
    x=np.arange(6)
    cs=[colors['ABCD'.index(n[0])] for n in names]
    for j,key in enumerate(['waypoint_pass','Hex12_pass']):
        bars=ax.bar(x+.19*(2*j-1),[z[n][key]*100 for n in names],.36,
            color=cs if j==0 else 'white',edgecolor=cs,lw=1.5,hatch='///' if j else '')
        ax.bar_label(bars,fmt='%.0f',padding=2,fontsize=8)
    ax.set_title(['50 Hz 盲考','5 Hz 盲考'][i],fontsize=12)
    ax.set_xticks(x,[n[0]+('*' if 'Plastic' in n else '') for n in names])
    ax.set_ylim(0,112);ax.set_yticks([0,25,50,75,100])
    if not i:ax.set_ylabel('通过率（%）')
    ax.set_xlabel('实心  全部五场     /     斜纹  Hex12')
panelC=panel(2,'能耗构成、路由集中度与局部谱半径')
names=arms[:4]+arms[6:10]
ax=panelC(.065,.16,.60,.78)
h=np.zeros(8)
for label,c,values in [('基础','#cdd9e1',np.full(8,.70)),('列活动','#3986a4',[z[n]['col'] for n in names]),
                  ('40 × 重塑','#db8054',[40*z[n]['remodel'] for n in names]),
                  ('12 × 探索与动作','#5b4c82',[12*z[n]['dither'] for n in names])]:
    ax.bar(np.arange(8),values,bottom=h,color=c,label=label,width=.73)
    h+=values
ax.set_ylim(0,h.max()*1.27)
ax.set_xticks(range(8),list('ABCDABCD'));ax.set_ylabel('每拍平均 ATP')
ax.set_xlabel('50 Hz                         5 Hz')
ax.legend(loc='upper center',ncol=2,fontsize=9)
ax=panelC(.71,.1,.30,.86);ax.axis('off')
for j,t in enumerate(['臂','Σp²','ρ(J₀)']):ax.text(.04+.35*j,.94,t,ha='center',fontsize=11)
for j,n in enumerate(names):
    y=.82-j*.108
    for k,t in enumerate([n[0],f"{z[n]['sum_p2']:.3f}",f"{s['eigen'][n[0]]['J']['radius']:.3f}"]):
        ax.text(.04+.35*k,y,t,ha='center',color=colors[j%4],weight='bold')
ax.axhline(.46,c='#bdcdd6')
panelD=panel(3,'探索和突触重塑的生命轨迹')
for j,key in enumerate(['sigma','atp_remodel']):
    ax=panelD(.11,.555-.452*j,.88,.357)
    for k,n in enumerate(names):
        y=[float(r[key]) for r in windows if r['group']==n and r['window']!='adapt']
        ax.plot(np.arange(7),y,color=colors[k%4],ls='--' if k>=4 else '-',marker='o' if k<4 else 's',ms=3,lw=1.7)
    ax.set_xticks(np.arange(7),['出生','风暴','伤前','刚受伤','适应早期','适应晚期','修复'] if j else [])
    ax.set_ylabel(['平均 σ','平均 |Δw|'][j])
    if j==0:ax.set_title('实线 50 Hz   /   虚线 5 Hz     ·     横轴按窗口排列',fontsize=10)
panelE=panel(4,'5 Hz 下的盲拍信号与价值学习')
for j,(key,title) in enumerate([('blind_td_share','盲拍 |δ| 份额（%）'),('trace','资格迹系数'),('gamma','价值差分系数 γ'),('norm_V','价值权重范数')]):
    ax=panelE(.065+.495*(j%2),.585-.51*(j//2),.422,.32)
    v=np.array([z[n][key] for n in names[4:]])*(100 if not j else 1)
    bars=ax.bar(np.arange(4),v,width=.62,color=colors)
    ax.set_ylim(0,max(.001,max(v))*1.26)
    ax.bar_label(bars,fmt='%.2f' if j in (0,3) else '%.3f',fontsize=9,padding=3)
    ax.set_xticks(range(4),list('ABCD'));ax.set_title(title,fontsize=11)
panelF=panel(5,'跨场地的六向余弦与航点速度')
for j,(key,title) in enumerate([('cos6','六向平均余弦'),('waypoint_mm_s','航点速度（mm/s）')]):
    ax=panelF(.11+.48*j,.08,.405,.83);ax.grid(False)
    data=np.array([[float(next(r[key] for r in by if r['group']==a and r['arena']==f)) for f in fields] for a in names])
    cm=LinearSegmentedColormap.from_list('heat',['#eff5f6','#91c8c9','#115966'])
    ax.imshow(data,aspect='auto',cmap=cm,vmin=min(0,data.min()),vmax=data.max())
    ax.set_xticks(range(5),['Q10','Q160','增益','C40','H170'],fontsize=9)
    ax.set_yticks(range(8),[n[0]+(' · 50 Hz' if i<4 else ' · 5 Hz') for i,n in enumerate(names)] if j==0 else [])
    ax.set_title(title,fontsize=11)
    ax.axhline(3.5,c='white',lw=3)
    for (i,k),val in np.ndenumerate(data):
        u=(val-min(0,data.min()))/(data.max()-min(0,data.min())+1e-15)
        ax.text(k,i,f'{val:.2f}' if not j else f'{val:.1f}',ha='center',va='center',color='white' if u>.67 else ink,fontsize=9)
fig.text(.055,.027,'盲考每组 160 个生命，Hex12 每组 32 个。航点要求全程直立且净接近速度 ≥ 40 mm/s。各臂为一次冻结选择，图中差异不能代表跨选育重复的不确定性。',color=muted,fontsize=11)
fig.savefig('figures/s15r9_basal_atp_sparse_td.png',dpi=260)
fig.savefig('tmp/preview.png',dpi=83)
