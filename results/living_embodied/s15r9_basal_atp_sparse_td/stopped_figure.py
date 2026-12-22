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
z=s['healthy']
evo=read('evolution')
windows=read('atp_xray')
gates=read('gate_detail')
eig=json.load(open('results/micro_rnn_spectrum.json'))
fig=plt.figure(figsize=(18,16),facecolor='#ffffff')
fig.text(.055,.966,'基础代谢与稀疏反馈',fontsize=25,weight='bold')
fig.text(.055,.938,'S1.5-R9    /    252 B 共享控制器     ·     75 代独立选育     ·     健康选拔 1,024 生命     ·     盲考未启动',fontsize=12,color=muted)
for i,t in enumerate(['A   密集','B   密集 + ATP','C   稀疏','D   稀疏 + ATP']):
    fig.text(.55+.109*i,.965,t,color=colors[i],fontsize=13,weight='bold')
fig.text(.55,.938,'冠军工程门检未通过    /    Hex12 保持封存    /    以下无盲考数据',fontsize=11,color="#a23d30")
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
panelB=panel(1,'健康选拔的四个冻结候选')
def bars(ax,v,fmt,cap):
    obj=ax.bar(range(4),v,color=colors,width=.59)
    ax.set_ylim(0,max(v)*1.23)
    ax.bar_label(obj,fmt=fmt,padding=3)
    ax.set_xticks(range(4),list('ABCD'))
    ax.set_title(cap,fontsize=11)
for j,(key,title) in enumerate([('K','能力 K'),('K_per_ATP','逐生命 K / 总 ATP')]):
    bars(panelB(.07+.485*j,.17,.40,.69),[z[n][key] for n in 'ABCD'],'%.3f',title)
fig.text(.594,.658,'每臂 8 个候选，按本臂训练频率和适应度选出。四个入选者的 U 均为 2。',color=muted)
panelC=panel(2,'每拍代谢构成与路由集中度')
ax=panelC(.065,.11,.60,.80)
h=np.zeros(4)
for label,c,values in [('基础','#cdd9e1',np.full(4,.70)),('列活动','#3986a4',[z[n]['atp_col'] for n in 'ABCD']),
                  ('40 × 重塑','#db8054',[z[n]['remodel_x40'] for n in 'ABCD']),
                  ('12 × 探索与动作','#5b4c82',[z[n]['dither_x12'] for n in 'ABCD'])]:
    ax.bar(np.arange(4),values,bottom=h,color=c,label=label,width=.65)
    h+=values
ax.set_ylim(0,h.max()*1.29)
ax.set_xticks(range(4),list('ABCD'));ax.set_ylabel('每拍平均 ATP')
ax.legend(loc='upper center',ncol=2,fontsize=9)
ax=panelC(.71,.1,.30,.86);ax.axis('off')
for j,t in enumerate(['臂','Σp²','ρ(J₀)']):ax.text(.04+.35*j,.87,t,ha='center',fontsize=11)
for j,n in enumerate('ABCD'):
    y=.69-j*.17
    for k,t in enumerate([n,f"{z[n]['sum_p2']:.3f}",f"{eig[n]['J']['radius']:.3f}"]):
        ax.text(.04+.35*k,y,t,ha='center',color=colors[j],weight='bold')
panelD=panel(3,'健康生命中的探索与重塑')
for j,key in enumerate(['sigma','atp_remodel']):
    ax=panelD(.11,.555-.452*j,.88,.357)
    for k,n in enumerate('ABCD'):
        y=[float(r[key]) for r in windows if r['arm']==n and r['window'] not in ('adapt_time_healthy','full')]
        ax.plot(np.arange(7),y,color=colors[k],marker='o',ms=4,lw=1.7)
    ax.set_xticks(np.arange(7),['0–20','20–40','50–60','60–70','70–150','220–300','300–330'] if j else [])
    ax.set_ylabel(['平均 σ','平均 |Δw|'][j])
    if j==0:ax.set_title('窗口单位为秒。健康选拔全程无风暴、损伤和修复。',fontsize=10)
panelE=panel(4,'本频选拔中的价值学习信号')
for j,(key,title) in enumerate([('blind_td_share','盲拍 |δ| 份额（%）'),('trace','资格迹系数'),('gamma','价值差分系数 γ'),('norm_V','价值权重范数')]):
    ax=panelE(.065+.495*(j%2),.585-.51*(j//2),.422,.32)
    v=np.array([z[n][key] for n in 'ABCD'])*(100 if not j else 1)
    bars(ax,v,'%.2f' if j in (0,3) else '%.3f',title)
panelF=panel(5,'冠军误差与硬阈值之比')
ax=panelF(.218,.19,.756,.707)
ax.grid(False)
matrix=[]
for name in 'ABCD':
    r=[x for x in gates if x['stage']=='champion' and x['arm']==name]
    matrix.append([max(float(x['action']) for x in r if x['hz']==hz)*1e5 for hz in ['50','5']]+
        [max(float(x['ATP_total']) for x in r)*1e5,float(r[0]['joint_max_all_cases'])*1e13,float(r[0]['imu_max_all_cases'])*1e13])
matrix=np.array(matrix).T
cm=LinearSegmentedColormap.from_list('bound',['#edf3f7','#b7d7e5','#f9d8bf','#b23832'])
ax.imshow(np.log10(matrix),cmap=cm,vmin=-2,vmax=1,aspect='auto')
ax.set_xticks(range(4),list('ABCD'))
ax.xaxis.tick_top()
ax.set_yticks(range(5),['动作 · 50 Hz','动作 · 5 Hz','总 ATP','关节置换','IMU 置换'])
for (i,j),v in np.ndenumerate(matrix):
    ax.text(j,i,f'{v:.4f}',va='center',ha='center',color='white' if v>2.5 else ink,weight='bold' if v>=1 else 'normal')
ax.set_xlabel('每项取所有宽度中的最大值    /    比值 ≥ 1 即失败',labelpad=10)
fig.text(.055,.027,'A 为温室两次重复均值和范围。B–E 使用已参与选拔的健康样本，A、B 臂为 50 Hz，C、D 臂为 5 Hz。F 使用固定的 256 拍合成输入。此图不能用于比较盲考或迁移能力。',color=muted,fontsize=11)
fig.savefig('figures/s15r9_basal_atp_sparse_td.png',dpi=260)
fig.savefig('tmp/preview.png',dpi=83)
