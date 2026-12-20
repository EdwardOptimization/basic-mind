from stats import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
def load(name):
 with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
rows=[r for a in arms for r in load('summary_'+a)]
for r in rows:
 for k in list(r):
  if k not in ['arena','arm'] and r[k]!='':r[k]=float(r[k])
 r['seed']=int(r['seed'])
def values(a,b,k):return vec(rows,a,b,k)
colors={E:'#096861',X:'#d4713c',F:'#405d8c',H:'#9b547e',R:'#8f9150'}
titles=['Quad8   /   front knees','Quad8   /   rear knees','Hex12   /   front + middle']
ink='#142b40';sub='#4f6274'
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ccd4d9','axes.titleweight':'bold','axes.titlecolor':ink,'text.color':ink,'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,'axes.axisbelow':True,'ytick.major.size':0})
fig=plt.figure(figsize=(17,18),facecolor='#fafbfa')
gs=fig.add_gridspec(4,3,left=.065,right=.967,bottom=.063,top=.902,hspace=.52,wspace=.23,height_ratios=[1.15,1,.78,1.65])
fig.text(.065,.966,'E2    /    Frozen 208 B plasticity across three injury tests',fontsize=24,weight='bold')
fig.text(.065,.943,'16 paired seeds per arm    •    176 continuous lives    •    signed goal progress in mm/s    •    falls retained    •    MuJoCo 4.2.0',fontsize=13,color=sub)
fig.legend(handles=[Line2D([0],[0],color=colors[b],lw=3,label=b) for b in [E,X,F,R,H]],loc='upper right',bbox_to_anchor=(.97,.937),ncol=5,frameon=False)
def clean(ax):
 ax.grid(axis='y',color='#dee5e9',lw=.7)
 ax.axhline(0,color='#adb7bd',lw=.8)
 ax.set_facecolor('#fafbfa')
for i,a in enumerate(arms):
 ax=fig.add_subplot(gs[0,i]);clean(ax)
 group=arms[a]
 data=np.stack([values(a,b,'pure_v') for b in group])
 ax.plot(np.arange(len(group)),data,color='#bcc8ce',lw=.8,alpha=.65)
 for j,b in enumerate(group):
  col=colors[b];z=data[j];med=np.median(z)
  ax.scatter(np.full(16,j),z,s=20,c=col,alpha=.72,zorder=3)
  ax.plot([j-.18,j+.18],[med]*2,lw=3,color=col)
  ax.text(j,.965,f'{med:.1f}',color=col,fontsize=11,weight='bold',ha='center',va='top',transform=ax.get_xaxis_transform())
 ax.axhline(40,ls=':',color='#86949d',lw=1)
 ax.set_xticks(range(len(group)),['Evo','Explore','Base','Random','Hand'][:len(group)])
 ax.set_ylim(min(-12,data.min()-10),max(55,data.max()*1.25))
 ax.set_xlim(-.4,len(group)-.6)
 ax.set_title('ABC'[i]+'    '+titles[i],loc='left',pad=11,fontsize=13)
 if not i:ax.set_ylabel('Pure window   /   paired, median above')
 ax=fig.add_subplot(gs[1,i]);clean(ax)
 for l,r,c in [(30,60,'#f7e8ce'),(60,270,'#e8eef3'),(270,300,'#dcefe9')]:ax.axvspan(l,r,color=c,alpha=.9)
 for b in reversed(group):
  t=np.mean([np.load(file(a,b,s))['v'].reshape(110,150).mean(1)*1000 for s in FORMAL],0)
  ax.plot(np.arange(1.5,330,3),t,color=colors[b],lw=1.85 if b==E else 1.1)
 ax.set_xticks([0,30,60,120,180,240,270,300,330]);ax.tick_params(labelsize=9);ax.set_xlim(0,330)
 ax.set_title('DEF'[i]+'    Lifetime   /   3 s bins',loc='left')
 ax.set_xlabel('Time since birth (s)')
 if not i:ax.set_ylabel('Mean progress (mm/s)')
 for x,t in [(45,'10×'),(165,'injury'),(285,'pure')]:ax.text(x,.94,t,ha='center',va='top',fontsize=9,transform=ax.get_xaxis_transform())
 ax=fig.add_subplot(gs[2,i]);clean(ax)
 for b in reversed(group):
  vals=[values(a,b,'start_%02d'%j).mean() for j in range(15)]
  ax.plot(np.arange(.5,15),vals,color=colors[b],lw=1.8 if b==E else 1.1)
 ax.set_xlim(0,15);ax.set_xlabel('Seconds after injury')
 ax.set_title('GHI'[i]+'    First 15 s   /   1 s bins',loc='left')
 if not i:ax.set_ylabel('Mean progress (mm/s)')
cs=load('contrasts')
ax=fig.add_subplot(gs[3,:2])
ax.set_facecolor('#fafbfa');ax.set_ylim(9.65,-.9);ax.spines['bottom'].set_visible(False)
ax.set_xticks([]);ax.set_yticks([])
ax.set_title('J    Paired differences   /   marginal 95% CI and globally adjusted p',loc='left',pad=20)
for x,t in [(0,'Evo minus'),(.31,'Window'),(.49,'CI'),(.695,'Mean Δ'),(.813,'t Holm'),(.912,'W Holm')]:
 ax.text(x,1.01,t,transform=ax.transAxes,weight='bold',fontsize=10)
lim=max(1,max(abs(float(r[k])) for k in ('ci_low','ci_high') for r in cs if r['id']!='3'))
ax.set_xlim(0,1)
for i,r in enumerate(cs):
 if i%2==0:ax.axhspan(i-.46,i+.46,color='#edf1f3')
 def label(x,s,c=ink):ax.text(x,i,s,va='center',color=c,fontsize=10)
 label(0,f"{i+1:02d}   {r['arena'].title()} / "+{X:'Explore',R:'Random',H:'Hand'}[r['against']])
 label(.31,r['metric'].replace('_v',''))
 col=colors[E] if int(r['passed']) else '#7b848c'
 den=lim if i!=2 else max(abs(float(r[k])) for k in ('ci_low','ci_high')) or 1
 x1,x2,x3=[.547+.127*float(r[k])/den for k in ('ci_low','mean_diff','ci_high')]
 ax.plot([.547,.547],[i-.4,i+.4],color='#c1c9cd')
 ax.plot([x1,x3],[i,i],color=col);ax.scatter(x2,i,color=col,s=30)
 for x,k in [(.695,'mean_diff'),(.813,'t_holm'),(.912,'w_holm')]:
  value=float(r[k]);label(x,f'{value:+.1f}' if k=='mean_diff' else f'{value:.3g}',col)
ax.text(0,-.055,f'CI spans ±{lim:.1f} mm/s. Row 03 uses a separate capture scale. Green indicates both Holm tests passed with positive Δ.',transform=ax.transAxes,fontsize=9)
ax=fig.add_subplot(gs[3,2]);ax.axis('off')
ax.set_title('K    EvoDNA   /   sleep and return',loc='left',pad=20)
for i,a in enumerate(arms):
 y=.97-i*.32
 def val(k):return values(a,E,k)
 rc=val('return_ms')[val('fall')==0]
 back=f'{np.median(rc):.0f} / {rc.max():.0f} ms' if len(rc) else 'n/a'
 ax.text(0,y,titles[i],weight='bold',color=colors[E],fontsize=12)
 ax.text(0,y-.055,f"Healthy updates   {val('healthy_updates').sum():.0f} / 24,000     •     Storm awake   {val('storm_awake').sum():.0f}",fontsize=10)
 ax.text(0,y-.11,f"Return median / max   {back}    (n = {len(rc)})")
 ax.text(0,y-.165,f"Silent mismatches   {val('silent_diff').sum():.0f}     •     Pure ≥ 40   {(val('pure_v')>=40).sum()} / 16")
 ax.text(0,y-.22,f"Healthy   {val('healthy_v').mean():.1f} mm/s     •     Falls   {int(val('fall').sum())} / 16")
fig.text(.065,.019,'Lifetime shading marks the storm, damaged exploration and pure probe. Return excludes fallen lives. All paired tests include every seed.',fontsize=11,color=sub)
fig.savefig('figures/e2_formal_three_arenas.png',dpi=180)
