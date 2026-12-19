import os
os.environ['MPLCONFIGDIR']=os.path.abspath('.mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report import *
def plot(d):
    by=d['by_size'];s=d['summary']
    colors=['#34445e','#d77d26','#457dcc','#00826d','#9397a4']
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#c9cfd7','text.color':'#20324a','axes.titleweight':'bold','axes.titlelocation':'left'})
    fig,axes=plt.subplots(3,2,figsize=(15,14))
    fig.subplots_adjust(left=.075,right=.98,bottom=.065,top=.89,hspace=.48,wspace=.2)
    fig.text(.075,.966,'B6    |    Symmetric messages, branching and blind locomotion',size=21,weight='bold')
    for ax in axes.ravel():
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.22)
    for ax,metric,title in zip(axes.ravel(),['one','ten','auc'],['A   One-step NRMSE','B   Ten-step NRMSE','C   Reflex AUROC']):
        ax.set_title(title,pad=12)
        for k in range(4):
            a=by[(by.arm=='normal')&(by.metric==metric)&(by.model==names[k])].groupby('size').value.mean().reindex(sizes)
            ax.plot(np.arange(12),a.values,color=colors[k],marker='os^D'[k],markersize=5,label=names[k],lw=2)
        ax.axvspan(8.5,11.45,color='#ebf4f2',zorder=-1)
        ax.set_xticks(np.arange(12),sizes,rotation=28)
    axes[1,0].axhline(.97,ls=':',color='#777777')
    def get(arm,suite,metric,k,g='all'):
        return s[(s.model==names[k])&(s.suite==suite)&(s.arm==arm)&(s.metric==metric)&(s.group==g)].iloc[0]
    ax=axes[1,1];ax.set_title('D   Scale   /   Ten-step NRMSE after edge reversal',pad=12)
    for k in range(4):
        x=[get(a,j,'ten',k)['mean'] for a,j in [('normal','Scale'),('transpose','Reversed-Scale')]]
        ax.bar(k-.18,x[0],.35,color=colors[k],alpha=.45)
        ax.bar(k+.18,x[1],.35,color=colors[k])
        ax.text(k,max(x),f'Δ {x[1]-x[0]:+.4f}',ha='center',va='bottom')
    ax.set_ylim(0,ax.get_ylim()[1]*1.1)
    ax.set_xticks(range(4),names[:4],rotation=12)
    ax.set_ylabel('Light = original    /    dark = transpose')
    for ax,title,ls in [(axes[2,0],'E   PostureTrack   /   MSE (rad²)',[('PostureTrack',j,'mse','all') for j in trees[1:]]),(axes[2,1],'F   EndRoot   /   Speed (mm/s)',[(end,'Pooled','speed',g) for g in ['reverse','all']]+[(end,'Scale','speed',g) for g in ['reverse','all']])]:
        ax.set_title(title,pad=12)
        m=5 if len(ls)==2 else 4
        for k in range(m):
            data=[get(arm,j,metric,k,g) for arm,j,metric,g in ls]
            x=np.arange(len(ls))+(k-(m-1)/2)*.8/m
            y=np.array([v['mean'] for v in data])
            ax.bar(x,y,.74/m,color=colors[k],label=names[k])
            ax.errorbar(x,y,yerr=[y-[v.lo for v in data],[v.hi for v in data]-y],fmt='none',color='#26364a',capsize=2,lw=1)
        ax.set_xticks(range(len(ls)),trees[1:] if m==5 else ['Pooled\nreverse','Pooled\nall','Scale\nreverse','Scale\nall'])
    fig.legend(*axes[2,0].get_legend_handles_labels(),ncol=5,loc='upper left',bbox_to_anchor=(.067,.951),frameon=False,fontsize=12)
    fig.text(.075,.014,'Five paired seeds   •   E and F show 95% t intervals   •   Pooled chains: C3, C4, C6, C8, C10   •   Reverse requires an exact transpose')
    fig.savefig('figures/b6_symmetric_norm_prior.png',dpi=165)
if __name__=='__main__':plot(tables())
