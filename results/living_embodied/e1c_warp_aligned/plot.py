import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from summary import *
from matplotlib.lines import Line2D
ink='#152f47';green='#008576';orange='#dc6932';blue='#4565ae';gray='#8799a8';paper='#f5f7f8'
colors=[ink,green,orange,blue,'#a86496']
plt.rcParams.update({'font.size':10,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ced6dc','legend.frameon':False,'axes.axisbelow':True,'font.family':'DejaVu Sans'})
def main():
 report=json.loads(Path('results/audit.json').read_text())
 fig=plt.figure(figsize=(18,11),facecolor=paper)
 gs=fig.add_gridspec(2,3,left=.054,right=.976,bottom=.10,top=.842,wspace=.235,hspace=.40,height_ratios=[1,1.09])
 axes=[fig.add_subplot(gs[0,i]) for i in range(3)]+[fig.add_subplot(gs[1,:2]),fig.add_subplot(gs[1,2])]
 for ax,title in zip(axes,['A    Controller residuals','B    RTX 5080 throughput','C    Transfer of the E1b controller','D    Independent C++ validation   /   seeds 17–24','E    Development   /   seeds 101–108']):
  ax.set_title(title,loc='left',fontweight='bold',fontsize=14,pad=14);ax.grid(axis='y',color='#e5eaed',linewidth=.8)
 a,b,c,d,e=axes
 errors=np.load('raw/errors.npy').reshape(110,150,5).max(1)
 for k,label in enumerate(['Action','Gate','Weight','State 1','State 2']):
  a.plot(np.arange(1,111)*3,np.maximum(errors[:,k],1e-10),label=label,lw=1.45,c=colors[k])
 a.axhline(1e-5,c=orange,ls='--');a.text(5,1.3e-5,'1e−5 limit',color=orange)
 a.set(yscale='log',ylim=(6e-11,4e-5),xlim=(0,330),xlabel='Time (s)   ·   3 s maxima, zeros at floor',ylabel='Maximum absolute difference')
 a.legend(loc='lower left',ncol=2,fontsize=9,frameon=True,facecolor='white',edgecolor='none',framealpha=.94)
 rows=bench();xx=np.arange(4)
 for k,key,label in [(0,'physics_steps_s','Physics'),(1,'closed_steps_s','Closed loop')]:
  vs=np.array([float(x[key])/1e6 for x in rows])
  bars=b.bar(xx+(k-.5)*.39,vs,width=.37,color=[gray,green][k],label=label)
  b.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
 b.set(xticks=xx,xticklabels=[x['B'] for x in rows],xlabel='Concurrent worlds',ylabel='Million physics substeps / s',ylim=(0,22))
 b.legend(loc='upper left')
 seeds,C,G=pair();x=pure(C);y=pure(G)
 c.plot([-8,215],[-8,215],ls='--',c=gray,lw=1)
 for u,co,label in [(seeds<100,blue,'17–24'),(seeds>100,orange,'101–108')]:
  c.scatter(x[u],y[u],s=52,edgecolor='white',alpha=.85,c=co,label=label)
 c.scatter(x,[-7]*16,marker='|',color=ink);c.scatter([-7]*16,y,marker='_',color=green)
 c.scatter(x.mean(),y.mean(),marker='D',color=ink,s=54,label='Mean')
 c.set(xlim=(-12,215),ylim=(-12,215),xlabel='C++ 4.2 pure speed (mm/s)',ylabel='Warp 4.2 pure speed (mm/s)')
 c.legend(loc='upper right',fontsize=9,frameon=True,facecolor='white',edgecolor='none',framealpha=.96)
 c.text(.96,.06,f'MAE {abs(x-y).mean():.1f} mm/s\nr = {np.corrcoef(x,y)[0,1]:.2f}',transform=c.transAxes,ha='right')
 n,z,ctr,sel=curve();n=n/1000
 lo,hi=np.quantile(ctr,[.25,.75],axis=1)
 d.fill_between(n,lo,hi,alpha=.13,color=green,label='Seed IQR')
 d.plot(n,ctr.mean(1),'-o',c=green,lw=2.6,ms=5,label='Center mean')
 d.plot(n,np.median(ctr,1),'--',color=blue,lw=1.7,label='Center median')
 d.axhline(z.mean(),ls=':',lw=1.6,color=ink,label=f'Prior mean {z.mean():.1f}')
 d.scatter(153.6,sel.mean(),marker='*',s=320,c=orange,edgecolor='white',zorder=4,label=f'Winner at gen 200  ·  {sel.mean():.1f}')
 d.set(xlim=(-2,204),xlabel='Completed training lives (thousands)',ylabel='Pure speed (mm/s)',xticks=[0,25,50,75,100,125,150,175,196.608],xticklabels=['0','25','50','75','100','125','150','175','196.6'])
 d.margins(y=.23);d.legend(ncol=5,loc='upper left',fontsize=9)
 rec=list(csv.DictReader(open('results/dev_summary.csv')))
 order=['EvoDNA-WarpAligned','Explore-Frozen','RandomDNA','L1e-HandRef','Frozen-Base']
 for i,arm in enumerate(order):
  p=np.array([float(r['scored_pure']) for r in rec if r['arm']==arm])
  e.scatter(i+np.linspace(-.17,.17,8),p,color=gray,s=25,alpha=.72,edgecolor='white',lw=.5)
  e.plot([i-.28,i+.28],[p.mean()]*2,color=green,lw=3)
  e.scatter(i,np.median(p),c=ink,marker='D',s=37,zorder=5)
  e.scatter(i,report['dev'][arm]['late'],color=orange,marker='^',s=52,zorder=5)
 e.axhline(75,color='#84969e',lw=1,ls='--')
 e.set(xticks=range(5),xticklabels=['EvoDNA','Explore','Random','HandRef','Base'],ylabel='Speed (mm/s)')
 e.margins(y=.19);e.legend(handles=[Line2D([],[],lw=3,color=green,label='Pure mean'),Line2D([],[],ls='',marker='D',color=ink,label='Median'),Line2D([],[],ls='',marker='^',color=orange,label='Late mean')],loc='upper left',fontsize=8,ncol=3)
 fig.text(.053,.945,'E1c   /   Warp-aligned evolution',fontsize=25,fontweight='bold')
 fig.text(.054,.905,'208-byte EvoDNA     •     196,608 training lives     •     4 paired environments per candidate     •     330 s CPU evaluation     •     falls scored at zero',fontsize=12)
 passed=[sum(x['passed'] for x in report[k].values()) for k in ('gate1','gate2')]
 fig.text(.976,.942,f'DEVELOPMENT STOP    /    Safety {passed[0]}/15     Performance {passed[1]}/9',ha='right',color=green if report['passed'] else orange,fontsize=13,fontweight='bold')
 fig.text(.054,.026,'MuJoCo Warp 4.2 (FP32) and MuJoCo 4.2 (FP64)   •   Same 50 Hz controller and elliptic contacts   •   Pure speed uses the last 30 s of injury, late speed the last 60 s.',color=ink)
 fig.savefig('figures/e1c_warp_aligned.png',dpi=175);plt.close(fig)
if __name__=='__main__':main()
