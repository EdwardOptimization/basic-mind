import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from lives import *
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
fig,axes=plt.subplots(3,3,figsize=(15.6,11.3))
fig.subplots_adjust(left=.065,right=.975,wspace=.27,hspace=.59,top=.858,bottom=.085)
ink='#142d43';pal=['#4865ab','#008778','#d3722d']; gray='#8795a4'
names=['M0   Rhythm','M1   Proprioception','M2   High exploration']
armnames=['StreamDNA','Babble','Random']
fig.text(.06,.952,'L1f   /   Blank newborns on Quad8',fontsize=24,weight='bold',color=ink)
fig.text(.06,.913,'DEV ONLY     4 shared seeds  ×  3 variants  ×  3 arms     /     720 s per life     /     50 Hz',color=ink,fontsize=12)
fig.text(.972,.953,'PRE-GATE STOP',ha='right',fontsize=17,color='#a33b2e',weight='bold')
fig.legend([Line2D([0],[0],color=c,lw=3)for c in pal],names,ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.982,.943))
a,b,c,d,e,f,g,h,i=axes.flat
for ax,txt,unit in zip(axes.flat,['A   Training champions','B   Short intact validation','C   Final 60 s by arm','D   Intact learning curves','E   Posture during infancy','F   Late / early exploration','G   Two forced inversions','H   Independent saturation probe','I   Injury without forced inversion'],['fitness','mm/s','mm/s','mm/s','upright fraction','sigma ratio','peak tilt from supine (deg)','minimum leg clearance (mm)','late mm/s']):
    ax.set_title(txt,loc='left',fontsize=12,pad=11,color=ink,weight='bold')
    ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#becad1')
    ax.grid(axis='y',color='#e2e9ec');ax.set_axisbelow(True);ax.set_ylabel(unit,color=ink)
    ax.tick_params(length=0,pad=5,colors=ink)
    ax.yaxis.set_major_locator(MaxNLocator(5))
for m,col in enumerate(pal):
    evo=np.load('raw/evo%d_archive.npz'%m)
    a.plot(evo['training'][:,:,:,0].mean(2).max(1),'.-',color=col)
    b.plot(evo['validation'][:,:,1].mean(1),'.-',color=col)
    for j,arm in enumerate(ARMS):
        x=np.array([np.load(path(m,arm,s)+'.npz')['metrics'] for s in DEV])
        y=x[:,-24000:-21000,0].mean(1);center=j+(m-1)*.24
        c.scatter(center+np.linspace(-.05,.05,4),y,color=col,s=20,alpha=.7)
        c.plot([center-.09,center+.09],[y.mean()]*2,color=col,lw=3)
        if j:continue
        for ax,dat in [(d,x[:,:15000,0]),(e,x[:,:15000,2]>.7)]:
            vals=dat.reshape(4,15,1000).mean(2)
            ax.plot(np.arange(10,300,20),vals.mean(0),'.-',color=col,lw=1.8)
        amp=x[:,12000:15000,3].mean(1)/x[:,:1500,3].mean(1)
        f.scatter(m+np.linspace(-.09,.09,4),amp,color=col,s=28)
        f.plot([m-.18,m+.18],[amp.mean()]*2,lw=3,color=col)
        for l,k in enumerate([15000,19500]):
            t=np.degrees(np.arccos(-x[:,k:k+4500,2].max(1)))
            g.scatter(l+(m-1)*.23+np.linspace(-.05,.05,4),t,color=col,s=25)
for ax in [a,b]:ax.set_xlabel('Generation');ax.set_xticks(range(0,13,3))
for ax in [d,e]:ax.set_xlabel('Time since birth (s)')
c.axhline(40,color='#a33b2e',ls='--');c.set_xticks(range(3),armnames);c.set_ylim(-3,45)
f.set_xticks(range(3),['M0','M1','M2']);f.axhline(1,ls='--',color=gray)
g.set_xticks([0,1],['Flip 1','Flip 2']);g.set_ylim(0,1.5)
g.text(.03,.9,'0 / 24 recoveries   ·   StreamDNA',transform=g.transAxes,color=ink)
x=np.genfromtxt('results/gap.csv',delimiter=',',skip_header=1)
for gain,marker in zip([.5,1.5,8],['o','s','^']):
    y=x[x[:,1]==gain];h.scatter(y[:,2],y[:,6]*1000,marker=marker,s=16,label=f'gain {gain}',alpha=.7)
h.set_xscale('log');h.set_xlabel('OU time constant (steps)');h.legend(fontsize=8,frameon=False,ncol=3,loc='lower center');h.set_ylim(17.3,21)
x=np.genfromtxt('results/upright_injury.csv',delimiter=',',skip_header=1)[:8,5].reshape(2,4)
i.axhline(0,lw=1,color=gray)
for s,y in zip(DEV,x.T):
    i.plot([0,1],y,'o-',color=pal[1],alpha=.65);i.text(1.045,y[1],str(s),va='center',fontsize=8)
i.set_xlim(-.2,1.28);i.set_xticks([0,1],['M1 StreamDNA','M1 Babble'])
fig.text(.06,.018,'A–B   Training worlds only.     C–G   Dots show seeds or 20 s means.     H   120 trials, no leg contact.     I   Separate paired diagnostic, excluded from gates.',color=ink,fontsize=10)
fig.savefig('figures/dev_diagnostics.png',dpi=170)
