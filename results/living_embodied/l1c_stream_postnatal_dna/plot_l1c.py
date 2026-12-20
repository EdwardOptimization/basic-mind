from run_l1c import *
import pandas as pd
os.environ['MPLCONFIGDIR']=os.path.abspath('.cache/mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
colors=['#007d75','#dd8214','#465ab3','#c34061','#52616c']
ink='#172c39'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a9b5bb','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink})
fig=plt.figure(figsize=(16,9.5))
gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,1],hspace=.5,wspace=.47,left=.055,right=.97,top=.85,bottom=.105)
fig.text(.055,.941,'L1c    /    Streaming plasticity after a four-channel polarity reversal',fontsize=21,weight='bold')
fig.text(.055,.907,'Quad8-3D    •    10 paired seeds    •    50 continuous lifetimes    •    20 ms control interval    •    common sealed policy',fontsize=12)
def label(ax,t):
 ax.set_title(t,loc='left',fontsize=13,weight='bold',pad=13)
 ax.grid(axis='y',color='#e5ebed',lw=.7)
 ax.set_axisbelow(True)
ax=fig.add_subplot(gs[0,0]);label(ax,'a    Local rule selection')
b=pd.read_csv('results/breeding_curve.csv')
for key,col in [('parent',colors[4]),('best',colors[0])]:
 ax.plot(b.generation+1,b[key],'.-',ms=10,color=col,label=key)
ax.legend(frameon=False);ax.set(xlabel='Generation  /  new seed pair each round',ylabel='Scenario fitness',xticks=range(1,9))
ax=fig.add_subplot(gs[0,1:]);label(ax,'b    Waypoint closure   /   3 s bins, mean ± SEM')
for l,h,name,tint in [(0,30,'Healthy','#eaf4ef'),(30,60,'10× noise','#f8f0d7'),(60,240,'Injury','#f1f4f7'),(240,270,'Return','#eaf4ef')]:
 ax.axvspan(l,h,color=tint);ax.text((l+h)/2,592,name,ha='center',weight='bold')
for j,(a,col) in enumerate(zip(arms,colors)):
 v=np.stack([np.load(f'raw/{a}_{s}.npz')['metrics'][:,0].reshape(90,150).mean(1)*1000 for s in range(101,111)])
 t=np.arange(90)*3+1.5;y=v.mean(0);se=v.std(0,ddof=1)/3
 ax.plot(t,y,color=col,lw=2,label=a,zorder=10-j)
 ax.fill_between(t,y-se,y+se,color=col,alpha=.10)
ax.set(xlim=(0,270),ylim=(-50,650),ylabel='mm/s',xlabel='Lifetime (s)',xticks=np.arange(0,271,30))
ax.legend(ncol=5,loc='center',bbox_to_anchor=(.51,.37),framealpha=.94)
sub=gs[1,:2].subgridspec(1,2,wspace=.27)
for j,(l,h,name) in enumerate([(9000,12000,'c    Late injury  /  seed 101'),(12000,13500,'Return  /  seed 101')]):
 ax=fig.add_subplot(sub[0,j]);label(ax,name)
 for a,col in zip(arms,colors):
  x=np.load(f'raw/{a}_101.npz')['pos'][l:h,:2];x=x-x[0]
  ax.plot(*x.T,color=col,lw=1.25)
  ax.scatter(*x[-1],s=25,color=col)
 ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('Δx (m)')
 if not j:ax.set_ylabel('Δy (m)')
fig.text(.055,.042,'Origin reset at each window.   Mean gate latency   •   DNA 100 ms    Hand 116 ms    MetaCritic 106 ms')
c=pd.read_csv('results/contrasts.csv',dtype={'pair':str})
for j,metric in enumerate(['late','caps']):
 ax=fig.add_subplot(gs[1,2+j]);label(ax,['d    Late speed','Late captures'][j])
 ax.axvline(0,color='#acb7bd',ls='--')
 for i,row in enumerate(c[c.metric==metric].itertuples()):
  col=colors[int(row.pair[0])]
  ax.plot([row.lo,row.hi],[3-i]*2,color=col,lw=2)
  ax.scatter(row.mean,3-i,facecolor=col if row.p_holm<.05 else 'white',edgecolor=col,s=58,zorder=5)
 ax.set(yticks=range(4),yticklabels=['H − M','D − M','D − H','D − F'],ylim=(-.5,3.5),xlabel=['Paired difference (mm/s)','Paired difference (count)'][j])
fig.text(.545,.042,'D DNA   H Hand   M MetaCritic   F Frozen    •    95% t intervals    •    filled if Holm p < .05')
fig.savefig('figures/l1c_stream_postnatal_dna.png',dpi=210)
