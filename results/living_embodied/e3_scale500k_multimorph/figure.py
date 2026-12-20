from stats import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
a=read('results/audit.json')
blue='#086C83';orange='#CE5A2B';ink='#152E41';gray='#567080';light='#CFDDE1';bg='#F6F9FA';green='#187B67'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':light,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'text.color':ink,
 'axes.labelsize':11,'axes.titleweight':'bold','axes.titlecolor':ink,'axes.titlesize':15,'axes.titlelocation':'left','legend.frameon':False,'legend.fontsize':10,'lines.linewidth':2.6,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
fig,ax=plt.subplots(2,2,figsize=(15.6,10.7),facecolor=bg)
fig.subplots_adjust(top=.797,bottom=.121,left=.074,right=.962,hspace=.57,wspace=.245)
fig.text(.046,.948,'E3  /  SCALE 500K      •      MULTIMORPH EVOLUTION',color=blue,size=12,weight='bold')
fig.text(.952,.948,'DEV STOP     /     SAFETY  15 OF 15      •      PERFORMANCE  5 OF 8',color=orange,size=11,ha='right',weight='bold')
fig.text(.046,.893,'Quad8 gains varied sharply across budgets and seeds',weight='bold',size=24)
fig.text(.046,.853,'503,808 Warp lives    /    164 candidates retested in FP64    /    Frozen generation 132 center    /    208-byte shared controller',size=13,color=gray)
def panel(p,label,title):
 p.set_facecolor('white');p.grid(axis='y',color='#E2EAEC',linewidth=.85)
 p.set_title(label+'   '+title,pad=15);p.tick_params(pad=7)
l,r,u,v=ax.ravel()
panel(l,'A','Held-out pure speed by training budget')
curve=a['curve'];x=np.array([z['lives']/1000 for z in curve[:5]])
for key,name,col in [('quad','Quad8',blue),('crawler','Crawler6',orange)]:
 y=[z[key+'_pure'] for z in curve[:5]]
 l.plot(x,y,'o-',c=col,label=name,ms=6)
 for i,(xx,yy) in enumerate(zip(x,y)):
  if i in [0,1] and key=='crawler':continue
  l.annotate(f'{yy:.1f}',(xx,yy),xytext=(2,9 if key=='crawler' or i>1 else -14),textcoords='offset points',ha='center',size=10,color=col,weight='bold')
l.set(xlim=(-24,538),ylim=(-16,240),xticks=[0,52,203,350,501],ylabel='Pure speed  (mm/s)',xlabel='Training lives  (thousands)   •   prior and generation centers')
l.legend(loc='upper left',ncol=2)
panel(r,'B','Training finalists across both bodies')
t=np.load('raw/tournament.npz');idx=t['loss']==0;j=int(t['chosen']);k=diagnostic()['quad_only_id']
x=physical(t['front'])[:,:,0].mean(1);y=physical(t['crawler'])[:,:,0].mean(1)
r.scatter(x[~idx],y[~idx],s=26,c=light,marker='x',lw=1.4,label='Infeasible')
r.scatter(x[idx],y[idx],s=29,c=blue,alpha=.63,lw=0,label='Feasible')
r.scatter(x[k],y[k],s=90,facecolor='white',edgecolor=ink,lw=1.6,marker='D',zorder=4)
r.scatter(x[j],y[j],marker='*',c=orange,s=245,edgecolor='white',zorder=5)
for z,tag,co,dy in [(j,'Selected',orange,24),(k,'Quad-only rank 1',ink,-66)]:
 r.annotate(tag,(x[z],y[z]),xytext=(-26,dy),textcoords='offset points',ha='right',color=co,size=10,weight='bold',bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=2),arrowprops=dict(arrowstyle='-',color=co,lw=1))
r.set(xlabel='Quad8 front  •  pure speed  (mm/s)',ylabel='Crawler6  •  pure speed  (mm/s)',ylim=(min(-10,y.min()-8),max(285,y.max()+30)),xlim=(min(-5,x.min()-5),x.max()+10))
r.legend(loc='upper left',ncol=2,handletextpad=.3,columnspacing=.85)
panel(u,'C','Development performance by seed')
s=np.arange(101,109)
dev=np.load('raw/dev0.npz');d=physical(dev['metrics'])[:,0];h=physical(np.load('raw/dev4.npz')['metrics'])[:,0]
u.bar(s,d,width=.55,color=blue,zorder=2)
u.axhline(40,color=gray,ls=(0,(3,3)),lw=1.3)
u.scatter(s,h,color=orange,marker='D',s=38,zorder=4,edgecolor='white',linewidth=.8)
for xx,yy in zip(s,d):u.text(xx,yy+5,f'{yy:.1f}',ha='center',color=blue,size=10,weight='bold')
u.set(xticks=s,ylim=(-8,219),ylabel='Pure speed  (mm/s)',xlabel='Quad8 front   •   4 of 8 reached 40 mm/s, 5 required')
u.legend(handles=[Patch(color=blue,label='EvoDNA-500k'),Line2D([],[],ls='',marker='D',color=orange,label='L1e-HandRef'),Line2D([],[],ls='--',color=gray,lw=1.2,label='40 mm/s')],loc='upper left',ncol=3,columnspacing=1.2)
panel(v,'D','Last 60 seconds of damage')
v.axvspan(270,300,color='#EBF4F6')
vel=dev['velocity'][:,12000:15000].reshape(8,12,250).mean(2)*1000
for i,y0 in enumerate(vel):
 v.plot(np.arange(242.5,300,5),y0,alpha=.55,color=blue if d[i]>=40 else orange,lw=1.5)
for b,co,tag in [(True,blue,'Reached 40'),(False,orange,'Below 40')]:
 v.plot(np.arange(242.5,300,5),vel[(d>=40)==b].mean(0),color=co,lw=3.2,label=tag)
v.axhline(0,c=gray,lw=.9);v.axvline(270,color=gray,ls='--',lw=1)
v.set(xlim=(240,300),xticks=np.arange(240,301,10),ylabel='Raw speed  (mm/s)',xlabel='Time since birth  (s)   •   5-second bins')
v.set_ylim(vel.min()-20,vel.max()+95)
v.text(.72,.91,'Pure window',color=blue,size=10,transform=v.transAxes,weight='bold')
v.legend(loc='upper left',ncol=2,columnspacing=1)
fig.text(.046,.045,'A–C   Fall-zero scoring. A uses seeds 17–24 after freezing. B uses training seeds 1–16 only. C retains all eight development seeds.',size=10.5,color=gray)
fig.text(.046,.022,'D   Thin lines show individual lives. Thick lines group seeds by final pure speed for description only. Formal arenas were not opened.',size=10.5,color=gray)
fig.savefig('figures/e3_scale500k_multimorph.png',dpi=200)
fig.savefig('tmp/preview.png',dpi=80)
