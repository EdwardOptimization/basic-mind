from engine import *
from metrics import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.stats import t as student
font='/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf'
fm.fontManager.addfont(font)
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'text.color':'#182e42','axes.labelcolor':'#354d62','xtick.color':'#405769','ytick.color':'#405769','xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False})
cols=['#1468b3','#00977f','#d75b24']
t,d=dev();assert select(t) is None
t.to_csv('results/dev_gates.csv')
p=d.pivot(index='seed',columns='arm',values='pure')
fig,ax=plt.subplots(3,2,figsize=(16,13),gridspec_kw={'height_ratios':[1,1,1.12]})
fig.subplots_adjust(left=.075,right=.97,bottom=.08,top=.868,hspace=.48,wspace=.30)
fig.text(.064,.952,'L1j   /   三组均未摆脱低速停滞',fontsize=23,weight='bold')
fig.text(.066,.919,'等预算独立育种   ·   每组 1,680 条训练生命   /   验证 17–24   /   开发 101–108   ·   全部保留翻倒样本',fontsize=12)
fig.text(.96,.954,'DEV STOP    /    正式样本未启封',fontsize=13,ha='right',color='#ba4919')
titles=['01   验证集纯突触均速  ·  圆点为训练选中代','02   纯突触速度  ·  同种子配对，粗线为中位数','03   330 秒连续生命  ·  8 条生命均值，5 秒分箱','04   伤后学习与纯突触探针  ·  10 秒分箱','05   开发配对差  ·  均值及未校正 95% t 区间','06   预门差距  ·  各指标实测值与通过线']
for b,title in zip(ax.flat,titles):
 b.set_title(title,loc='left',fontsize=13,pad=13,weight='bold');b.grid(axis='y',color='#dfebef',lw=.75)
for b in ax.flat[:4]:b.set_ylabel('mm/s')
a,b,c,e,f,h=ax.flat
for seed,row in p.iterrows():
 b.plot([0,1,2],[row['Exp-'+k] for k in ARMS],lw=.8,color='#c4cfd7',zorder=1)
for i,(arm,col) in enumerate(zip(ARMS,cols)):
 evo=pd.read_csv('results/evolution_'+arm+'.csv')
 a.plot(evo.generation,evo.val_pure,color=col,lw=1.65,label=arm)
 a.scatter(t.loc[arm,'g'],t.loc[arm,'val'],s=80,c=col,edgecolors='white',zorder=4)
 vals=p['Exp-'+arm];b.scatter(np.full(8,i),vals,color=col,s=42,zorder=3,alpha=.83)
 b.hlines(vals.median(),i-.16,i+.16,color=col,lw=3,zorder=4)
 y=np.stack([np.load(f'raw/dev_Exp-{arm}_{s}.npy')[:,0] for s in p.index])
 c.plot(np.arange(2.5,330,5),y.reshape(8,66,250).mean((0,2)),c=col,lw=1.8,label=arm)
 e.plot(np.arange(5,240,10),y[:,3000:15000].reshape(8,24,500).mean((0,2)),c=col,lw=2,label=arm)
a.set(xlim=(0,24),xlabel='代次',xticks=np.arange(0,25,3));a.legend(ncol=3,frameon=False)
b.set(xlim=(-.43,2.43),xticks=range(3),xticklabels=[f'{k}    {int(t.loc[k,"ge40"])}/8 ≥ 40' for k in ARMS]);b.axhline(40,ls='--',lw=1,color='#8092a3')
c.set(xlim=(0,330),xticks=[0,30,60,120,180,240,270,300,330],xlabel='生命时间（秒）')
c.axvspan(30,60,color='#d7e6fa',alpha=.7);c.axvspan(270,300,color='#fcedca');c.text(45,250,'风暴',ha='center');c.text(285,250,'纯探针',ha='center')
e.set(xlim=(0,240),xticks=np.arange(0,241,30),xlabel='伤后时间（秒）');e.axvspan(30,60,color='#eaf2f7');e.axvspan(180,210,color='#eaf2f7');e.axvspan(210,240,color='#fcedca');e.axhline(0,c='#8394a2',lw=.8)
e.legend(ncol=3,frameon=False,loc='upper center');e.set_ylim(top=e.get_ylim()[1]*1.24)
pairs=[('AB − A','Exp-AB','Exp-A'),('AB − B','Exp-AB','Exp-B')]+[(k+' − 探索','Exp-'+k,'Explore-Frozen-'+k) for k in ARMS]+[(k+' − 随机','Exp-'+k,'RandomDNA-'+k) for k in ARMS]
f.axvline(0,color='#7a8c9a',lw=1)
out=[]
for i,(label,l,r) in enumerate(pairs):
 v=p[l]-p[r];m=v.mean();w=student.ppf(.975,7)*v.sem()
 out.append(dict(lhs=l,rhs=r,mean=m,lo=m-w,hi=m+w,positive=(v>0).sum()))
 f.errorbar(m,i,xerr=w,fmt='o',capsize=3,c=('#34475d' if i<2 else cols[(i-2)%3]))
 f.text(158,i,f'{m:+.1f}',ha='right',va='center')
pd.DataFrame(out).to_csv('results/dev_contrasts.csv',index=False)
f.set(yticks=range(8),yticklabels=[x[0] for x in pairs],xlim=(-135,165),ylim=(7.6,-.6),xlabel='纯突触速度差（mm/s）')
names=['gain','median','pure','late','ge40','vs_explore','vs_random','rise'];limits=np.array([25,60,75,80,6,35,30,20]);numbers=t[names].values.astype(float).T
h.grid(False);h.imshow(numbers/limits[:,None],cmap=mpl.colors.ListedColormap(['#f6d3c3','#f8eee2','#cdece5']),norm=mpl.colors.BoundaryNorm([-100,.5,1,100],3),aspect='auto')
h.set(xticks=range(3),xticklabels=ARMS,yticks=range(8),yticklabels=['验证增益 ≥25','中位数 ≥60','纯均速 ≥75','末速 ≥80','达标数 ≥6','超探索 ≥35','超随机 ≥30','爬升 ≥20'])
for i,j in np.ndindex(numbers.shape):h.text(j,i,f'{numbers[i,j]:.1f}' if i!=4 else f'{int(numbers[i,j])}/8',va='center',ha='center',fontsize=11)
fig.text(.065,.021,'绿色为过线项。缺少同预算育种的 00 臂，交互项不可估计。正式 12 项双 Holm 检验未执行，无正式森林图。',fontsize=11)
fig.savefig('figures/l1j_factorial_ab.png',dpi=180)
fig.savefig('.tmp/preview.png',dpi=74)
