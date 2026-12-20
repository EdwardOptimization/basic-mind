"""Post-lock rendering from sealed protocol outputs. No simulation."""
from guard import *
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
def read(name):
 with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def column(r,k):return np.array([float(d[k]) for d in r])
def main(name):return [d for d in read(name) if d.get('arm')=='CrutchFree-StreamDNA']
def title(ax,label):
 ax.set_title(label,loc='left',pad=12,fontsize=13,fontweight='bold')
 ax.set_axisbelow(True);ax.grid(axis='y',color='#e2e8ee',linewidth=.7)
ink='#162a40';green='#087e71';orange='#ce592a';grey='#728295';blue='#3569a5'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bcc9d3','xtick.major.size':0,'ytick.major.size':0,'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(15.5,10.2),facecolor='white')
grid=fig.add_gridspec(2,2,left=.065,right=.962,top=.855,bottom=.108,wspace=.29,hspace=.40)
fig.text(.055,.938,'L1h   /   Online latent plasticity after knee failure',fontsize=22,fontweight='bold')
fig.text(.055,.899,'26 evolved parameters   ·   40 residual synapses   ·   128 continuous lives   ·   All falls retained',fontsize=12,color=grey)
ax=fig.add_subplot(grid[0,0]);title(ax,'A    Validation stayed separate from selection')
r=read('evolution');y=column(r,'pure_v');ax.plot(range(1,29),y[1:-1],color=blue,lw=2,marker='.',ms=6)
ax.axhline(y[0],color=grey,ls='--')
ax.axhline(y[0]+25,color=orange,ls=':',lw=1.6)
ax.scatter([7],[y[-1]],s=102,edgecolor='white',color=green,zorder=4)
ax.annotate('Selected   44.56',xy=(7,y[-1]),xytext=(1,72),arrowprops=dict(arrowstyle='->',color=green),color=green,fontweight='bold')
ax.text(28,10,'Initial population   17.23',color=grey,ha='right')
ax.text(28,78,'Dotted line   Gate (+25)',color=orange,ha='right')
ax.set(xlim=(0,29),ylim=(0,87),ylabel='Pure progress (mm/s)',xlabel='Elite distribution update',xticks=[1,7,14,21,28])
ax=fig.add_subplot(grid[0,1]);title(ax,'B    Formal outcomes varied widely across seeds')
for i,(name,label,color) in enumerate(zip(['dev_summary','summary','unseen_rear_summary'],['Dev · front','Formal · front','Formal · rear'],[grey,green,blue])):
 r=main(name);y=column(r,'pure_v')
 jitter=(np.arange(len(y))*7%len(y)/len(y)-.45)*.45
 for j,d in enumerate(r):
  ax.scatter(i+jitter[j],y[j],marker='x' if float(d['fall']) else 'o',s=42,color=color,alpha=.85)
 ax.hlines(y.mean(),i-.31,i+.31,color=ink,lw=2)
 ax.text(i+.32,y.mean()+3,f'{y.mean():.1f}',fontsize=10,ha='left')
ax.set(xticks=range(3),xticklabels=['Dev · front (4)','Formal · front (16)','Formal · rear (16)'],xlim=(-.47,2.6),ylim=(-35,220),ylabel='Pure progress (mm/s)')
ax.legend(handles=[Line2D([0],[0],color=ink,lw=2,label='Mean'),Line2D([0],[0],color=grey,ls='none',marker='x',label='Fall')],frameon=False,loc='upper left',ncol=2)
ax=fig.add_subplot(grid[1,0]);title(ax,'C    Front knees   /   Progress over time')
a=np.load('raw/formal.npy',mmap_mode='r')
h=np.load('raw/hand.npy',mmap_mode='r')
ax.axvspan(210,240,color='#e1f2ec')
for group,label,color in [(a[0:64:4],'StreamDNA',green),(h,'HandRef',orange),(a[2:64:4],'RandomDNA',blue),(a[1:64:4],'Explore-Frozen',grey)]:
 y=group[:,3000:15000,0].reshape(16,24,500).mean((0,2))*1000
 ax.plot(np.arange(5,240,10),y,lw=2 if color==green else 1.5,label=label,color=color)
ax.set(xlim=(0,240),xticks=[0,30,60,90,120,150,180,210,240],ylim=(-18,100),xlabel='Seconds since damage   /   10 s bins',ylabel='Mean progress (mm/s)')
ax.text(225,92,'Pure',color=green,ha='center',va='top',fontweight='bold')
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
ax=fig.add_subplot(grid[1,1]);title(ax,'D    Paired effects   /   1 of 10 passed both tests')
r=read('contrasts');labels=['C1   Explore · late','Explore · captures','Base · pure','Self · late − early','C2   Random · late','Random · pure','C3   Hand · late','Hand · pure','C4   Explore · late','Explore · pure']
ax.axvline(0,color=grey,lw=1)
for i,d in enumerate(r):
 x,lo,hi=[float(d[k]) for k in ['diff','lo','hi']]
 active=d['pass']=='True'
 color=green if active else grey
 ax.plot([lo,hi],[i,i],color=color,lw=2)
 ax.scatter(x,i,color=color,s=58 if active else 30,marker='D' if active else 'o')
 ax.text(81,i,f'{x:+.2f}',va='center',color=color,fontsize=10,fontweight='bold' if active else 'normal')
ax.set(yticks=range(10),yticklabels=labels,ylim=(9.7,-.7),xlim=(-48,104),xticks=[-40,-20,0,20,40,60,80],xlabel='StreamDNA minus comparator   /   95% paired t intervals')
ax.tick_params(axis='y',labelsize=9)
fig.text(.055,.031,'Pure = final 30 s without exploration or weight updates.   Effects in mm/s except captures (count).   Intervals are unadjusted.   Green diamond = both Holm-adjusted p < 0.05.',color=grey,fontsize=10)
fig.savefig('figures/l1h_online_latent_stream_dna.png',dpi=175)
fig.savefig('tmp/preview.png',dpi=76)
