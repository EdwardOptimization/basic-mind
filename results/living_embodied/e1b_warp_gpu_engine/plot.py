from tables import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
navy='#10263B';teal='#008777';sun='#C05030';blue='#30699D';gray='#617584';pale='#BFD1DF'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':gray,'axes.edgecolor':pale,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'legend.frameon':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def render():
 evo,sim,a=audit();dev=read('results/dev_summary.csv')
 fig=plt.figure(figsize=(16,11),facecolor='#F5F8FA')
 fig.text(.05,.952,'E1b   /   WARP',color=teal,fontsize=13,fontweight='bold')
 fig.text(.05,.905,'Can an evolved synapse transfer between simulators?',fontsize=24,fontweight='bold')
 fig.text(.05,.866,'RTX 5080   /   MuJoCo Warp 4.2 FP32     •     CPU   /   MuJoCo 4.2 FP64     •     131,072 training lives     •     208-byte genome',fontsize=12,color=gray)
 fig.text(.95,.952,'PRE-GATE STOP' if not a['formal_lives'] else 'FORMAL EVALUATION',ha='right',color=sun,fontweight='bold',fontsize=13)
 ax,sc,cu,ar=[fig.add_axes(z,facecolor='white') for z in [[.075,.535,.376,.24],[.565,.535,.375,.24],[.075,.153,.376,.24],[.565,.153,.375,.24]]]
 for i,(p,title) in enumerate(zip([ax,sc,cu,ar],['Throughput by batch size','Paired pure-window velocity','Learning across generations','Development arms   /   front knees'])):
  p.text(0,1.19,'ABCD'[i],transform=p.transAxes,color=teal,fontsize=14,fontweight='bold')
  p.text(.055,1.19,title,transform=p.transAxes,fontsize=14,fontweight='bold')
  p.grid(axis='y',color='#E6EDF2',lw=.9);p.tick_params(pad=7)
 b=np.arange(4)
 for key,c,offset,label in [('phys',pale,-.18,'Physics only'),('loop',teal,.18,'Full loop')]:
  bars=ax.bar(b+offset,[r[key] for r in a['speed']],.34,color=c,label=label)
  ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
 ax.set_xticks(b,[f"{r['B']:,}" for r in a['speed']])
 ax.set_ylim(0,max(max(r['phys'],r['loop']) for r in a['speed'])*1.24)
 ax.set_ylabel('Million substeps / s');ax.axhline(1.58,color=sun,lw=1.5,ls='--',label='CPU reference')
 ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.0),ncol=3,fontsize=9)
 ax.set_xlabel('Concurrent worlds')
 vals=[]
 for g,c,l in [('track',blue,'Tracking · 5 checkpoints'),('dev',sun,'Development · final')]:
  z=[r for r in sim if r['split']==g]
  x,y=([r[k+'_pure_v'] for r in z] for k in ('warp','cpu'))
  vals.extend(x+y)
  sc.scatter(x,y,s=55 if g=='dev' else 31,c=c,alpha=.91 if g=='dev' else .54,edgecolor='white',lw=.6,label=l)
 lo=min(vals);hi=max(vals);pad=(hi-lo)*.1
 sc.plot([lo-pad,hi+pad],[lo-pad,hi+pad],ls='--',color=gray,zorder=0,lw=1)
 sc.set_xlim(lo-pad,hi+pad);sc.set_ylim(lo-pad,hi+pad)
 sc.set_xlabel('Warp   /   mm s⁻¹');sc.set_ylabel('CPU   /   mm s⁻¹')
 sc.legend(loc='lower left',bbox_to_anchor=(-.02,1),ncol=2,fontsize=9)
 x=np.array([r['training_lives'] for r in evo])
 cu.plot(x,[r['track185_pure'] for r in evo],c=teal,lw=1.4,label='Warp 185 s')
 for k,c,mark,l in [('warp330_pure',blue,'s','Warp 330 s'),('cpu330_pure',sun,'o','CPU 330 s')]:
  cu.plot(x[::16],[r[k] for r in evo[::16]],c=c,lw=1.7,marker=mark,ms=5,label=l)
 cu.axhline(a['prior_mean'],color=gray,lw=1,ls=':')
 cu.legend(loc='lower left',bbox_to_anchor=(-.02,1),ncol=3,fontsize=9)
 cu.set_ylabel('Tracking pure mean   /   mm s⁻¹');cu.set_xlabel('Completed training lives')
 cu.set_xticks(x[::16]);cu.xaxis.set_major_formatter(FuncFormatter(lambda n,p:f'{n:,.0f}'))
 cu.tick_params(axis='x',labelsize=9)
 for j,k in enumerate(arms):
  x=numeric(dev,k,'pure_v');c=teal if j==0 else blue
  ar.scatter(j+np.linspace(-.19,.19,8),x,color=c,s=25,alpha=.55,edgecolors='white',lw=.5)
  ar.plot([j-.28,j+.28],[x.mean()]*2,color=navy,lw=2.6)
 ar.axhline(75,color=sun,ls='--',lw=1.2);ar.set_xlim(-.55,4.55)
 ar.set_xticks(range(5),['EvoDNA','Explore\nFrozen','Random\nDNA','L1e\nHandRef','Birth'])
 ar.set_ylabel('Pure velocity   /   mm s⁻¹')
 ar.text(.0,1.055,'Eight paired seeds per arm    •    Bars show means    •    Dashed line at 75',transform=ar.transAxes,fontsize=9,color=gray)
 msg='Formal seeds unopened' if not a['formal_lives'] else f"Formal contrasts supported   {sum(r['passed']=='True' for r in read('results/contrasts.csv'))} / 8"
 shared='Shared GPU' if any(r['other']!='无' for r in a['speed']) else 'No other compute PID observed'
 fig.text(.05,.045,f"{shared} during benchmark   •   CPU reference from 30 threads   •   Paired evaluations use 330 s lives   •   {msg}",fontsize=11,color=gray)
 fig.savefig('figures/e1b_warp_gpu_engine.png',dpi=200)
if __name__=='__main__':render()
