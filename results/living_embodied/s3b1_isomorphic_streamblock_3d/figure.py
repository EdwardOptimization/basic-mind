from analysis import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,
 'axes.edgecolor':'#acb8bf','axes.labelcolor':'#394f5b','text.color':'#182f3a','xtick.color':'#394f5b',
 'ytick.color':'#394f5b','font.size':10,'axes.titlesize':13,'axes.titleweight':'bold','axes.titlepad':12})
fig,axs=plt.subplots(2,3,figsize=(16,9))
fig.subplots_adjust(left=.06,right=.98,top=.81,bottom=.115,wspace=.29,hspace=.47)
fig.text(.06,.935,'S3-B1    /    Walking, delayed recall and novelty',fontsize=23,weight='bold')
fig.text(.06,.887,'Native MuJoCo 4.2   •   3 evolutionary seeds per arm   •   32 paired lives per body   •   Width 64 unless specified',fontsize=12)
colors=['#006e71','#bc581b','#6352a2']
labels=['A   Isomorphic','B   FlatTau','C   System-1']
fig.legend([Line2D([0],[0],color=c,lw=3) for c in colors],labels,ncol=3,loc='upper right',bbox_to_anchor=(.99,.97),frameon=False)
data=read()
bl=['Quad8','Crawler6','Hex12']
for ax,title in zip(axs.flat,['a   Childhood walking','b   After the delay','c   A  •  Causal controls','d   Control during Go','e   Predictive coding','f   Width transfer']):
 ax.set_title(title,loc='left')
 ax.grid(axis='y',alpha=.19)
 ax.set_axisbelow(True)
 ax.axhline(0,color='#94a0a7',lw=.8)
def m(b,i,j,case='N64'):
 return data[b,case][i*3:i*3+3,:,j].mean(1)
def group(ax,index,alternate=None):
 for i,col in enumerate(colors):
    for j,b in enumerate(all_bodies):
        x=j+(i-1)*.23
        y=m(b,i,index)
        ax.scatter(np.full(3,x),y,color=col,alpha=.5,s=15)
        ax.plot([x-.078,x+.078],[y.mean()]*2,lw=3,color=col)
        if alternate:
            v=m(b,i,alternate[0],alternate[1]).mean()
            ax.scatter(x,v,marker='D',color='white',s=35,edgecolor=col,zorder=4)
 ax.set_xticks(range(3),bl)
 ax.set_xlim(-.5,2.5)
a,b,c,d,e,f=axs.flat
group(a,20)
a.axhline(.05,color='#839099',ls='--')
a.set_ylabel('Signed projection K')
a.set_xlabel('Dashed line marks the Gate 0 threshold')
group(b,0,(0,'long'))
b.set_ylabel('Signed projection K')
b.set_xlabel('Bar   2.5 s      ◇   4.5 s')
for j,case in enumerate(['N64','NoPlastic','WrongCue','DoubleScale']):
    xs=np.arange(3)+(j-1.5)*.19
    c.scatter(xs,[m(body,0,0,case).mean() for body in all_bodies],color=colors[0],marker=['o','s','x','D'][j],label=['Intact','No plasticity','Wrong cue','2× units'][j],s=38)
c.set_xticks(range(3),bl)
c.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=9)
c.set_ylabel('Signed projection K')
c.set_ylim(-.01,.01)
c.text(.5,.83,'All |mean K| < 2 × 10⁻¹⁰',ha='center',transform=c.transAxes)
group(d,21,(3,'N64'))
d.set_ylabel('Control RMS')
d.set_xlabel('Bar   familiar      ◇   unseen')
group(e,9,(10,'N64'))
e.set_ylabel('Whole-bus reconstruction R²')
e.set_xlabel('Bar   familiar      ◇   unseen')
e.axhline(.30,color='#839099',ls='--')
for i,col in enumerate(colors):
 for j,body in enumerate(all_bodies):
    f.plot(range(3),[m(body,i,0,case).mean() for case in cases[:3]],color=col,marker='o',ms=3,ls=['-','--',':'][j])
f.set_xticks(range(3),['32','64','128'])
f.set_ylabel('Signed projection K')
f.legend([Line2D([0],[0],ls=ls,color='#384f61') for ls in ['-','--',':']],bl,ncol=3,fontsize=9,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.125))
fig.text(.06,.023,'Dots in a, b, d and e show individual champions. Bars and diamonds show arm means. Hex12 was held out through selection and parity clearance.',fontsize=10)
fig.savefig('cache/preview.png',dpi=78)
fig.savefig('figures/s3b1.png',dpi=175)
