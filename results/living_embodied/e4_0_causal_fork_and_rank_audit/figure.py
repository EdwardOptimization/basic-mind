from analyze import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
ink='#122F41';dim='#506676';grid='#DBE5EB';teal='#007E76';blue='#265CAF';orange='#CF5718';purple='#7753A5'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':dim,'xtick.color':dim,'ytick.color':dim,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grid,'axes.titlecolor':ink,'text.color':ink,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':11,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
s=json.loads((D/'summary.json').read_text())
f=read('forks.csv');ranks=read('ranks.csv')
fig=plt.figure(figsize=(16,16.5),facecolor='white')
def line(y):fig.add_artist(Line2D([.05,.96],[y,y],transform=fig.transFigure,c=grid,lw=1))
def title(y,txt,sub):
    fig.text(.05,y,txt,fontsize=15,weight='bold',va='center')
    fig.text(.96,y,sub,fontsize=11,color=dim,ha='right',va='center')
fig.text(.05,.972,'E4.0    /    CAUSAL FORKS     +     SIM-TO-SIM RANKING',color=teal,fontsize=12,weight='bold')
fig.text(.05,.942,'Learned weights carry progress. Warp misses the leaders.',fontsize=23,weight='bold')
fig.text(.05,.919,'Quad8 double-front injury   •   24 paired development seeds per DNA   •   30 s readout   •   Error bars show 95% t intervals of the mean',fontsize=12,color=dim)
line(.905)
ax=fig.add_axes([.075,.715,.405,.145]);ax.grid(axis='y',color=grid)
ax.set_title('A    Net approach by branch',fontsize=14)
ax.axhline(0,color=dim,lw=.8)
for i,(d,color,marker) in enumerate(zip(anchors,[blue,orange],['o','D'])):
    a=get(f,d,'main')
    y=np.array([a[b]['v'] for b in branches]);xx=np.arange(8)+.12*(2*i-1)
    ax.scatter((xx[:,None]+np.linspace(-.068,.068,24)).flatten(),y.flatten(),s=8,c=color,alpha=.18,lw=0)
    ax.errorbar(xx,y.mean(1),yerr=st.sem(y,axis=1)*st.t.ppf(.975,23),fmt=marker,c=color,ms=6,capsize=3,lw=1.8,label=d)
ax.set(xticks=range(8),xticklabels=['Pre','P','N','L','R','Z','K','Anneal'],ylabel='Net approach  (mm/s)',ylim=(-55,275))
ax.legend(loc='upper left',ncol=2,frameon=False,bbox_to_anchor=(.0,1.04))
ax=fig.add_axes([.635,.715,.318,.145])
ax.set_title('B    Paired effects',fontsize=14)
ax.axvline(0,lw=1,color=dim);ax.grid(axis='x',color=grid)
ax.axhspan(2-.49,2+.49,color='#E5F5EF')
for i,(d,color,mark) in enumerate(zip(anchors,[blue,orange],['o','D'])):
    for j,k in enumerate(contrasts):
        v=s['fork'][d]['pairs'][k];y=5-j+.135*(1-2*i);m=v['mean']
        ax.errorbar(m,y,xerr=[[m-v['lo']],[v['hi']-m]],fmt=mark,c=color,ms=5,capsize=3,lw=1.6)
        ax.text(v['hi']+3,y,f'{m:+.1f}',color=color,va='center',fontsize=9,weight='bold')
ax.set(yticks=range(5,-1,-1),yticklabels=['N − P    Noise','L − N    Writing','R − L    Statistics','P − Z    Weights','K − P    Kick','A − P    Anneal'],xlabel='Difference in net approach  (mm/s)',xlim=(-61,145),ylim=(-.55,5.55))
line(.672)
title(.651,'C    Two upright valleys, different motion','N rescued 0/1 in each DNA    •    At least 4 cases required per DNA')
z=np.load(D/'ticks.npz');ids=list(map(tuple,z['id']));v=z['raw']
tracecols={'P':ink,'N':teal,'K':orange,'A_anneal':purple}
for i,(d,seed) in enumerate([('E1c','1110'),('E3','1102')]):
    ax=fig.add_axes([.075+.311*i,.472,.261,.128])
    ax.set_title(f'{d}   /   {seed}     '+['Near standstill','Moving away'][i])
    ax.grid(axis='y',color=grid)
    ax.axvspan(275,276,color='#FBE6D6');ax.axhline(0,color=dim,lw=.7)
    for b,c in tracecols.items():
        y=v[ids.index((d,'main',seed,b)),:,0]
        ax.plot(np.linspace(270,300,1501),np.r_[0,y.cumsum()/50000],c=c,lw=2 if b=='P' else 1.6,label='Anneal' if b=='A_anneal' else b,ls='--' if b=='K' else '-')
    ax.set(xlim=(270,300),xlabel='Life time  (s)',xticks=[270,275,280,285,290,295,300])
    if i==0:
        ax.set_ylabel('Cumulative net approach  (m)')
        ax.legend(ncol=4,loc='upper left',frameon=False,fontsize=9,columnspacing=1,handlelength=1.4)
ax=fig.add_axes([.708,.472,.245,.128])
ax.set_title('Motion before and after withdrawal')
for j,(name,c) in enumerate([('vxy',blue),('v',teal)]):
    vals=[get(f,d,'main')[b][name][pit(get(f,d,'main'))][0] for d in anchors for b in ('pre','P')]
    xx=np.array([0,1,2.4,3.4])+.19*(2*j-1)
    ax.bar(xx,vals,width=.35,color=c,label=['XY speed','Approach'][j])
    for x,m in zip(xx,vals):ax.text(x,m+5 if m>0 else m-4,f'{m:.0f}',ha='center',va='bottom' if m>0 else 'top',fontsize=9)
ax.axhline(0,color=dim,lw=.8);ax.set(xticks=[0,1,2.4,3.4],xticklabels=['Pre','P','Pre','P'],ylabel='mm/s',ylim=(-65,255))
ax.text(.5,-55,'E1c',ha='center',weight='bold');ax.text(2.9,-55,'E3',ha='center',weight='bold')
ax.legend(ncol=2,loc='upper left',frameon=False,fontsize=9)
line(.428)
title(.404,'D    Candidate ranks against C++ Long','32 candidates   ×   8 seeds   ×   2 bodies   ×   4 modes     /     2,048 lives')
fig.text(.05,.38,'S rank   •   1 is best   •   Headers show ρ and Top-8 hits',color=dim,fontsize=11)
for i,(txt,c) in enumerate([('Top-8 hit',teal),('Missed leader',orange),('Other', '#90A5B5')]):
    fig.text(.59+i*.133,.38,'●  '+txt,color=c,weight='bold',fontsize=11)
for i,n in enumerate([8,6]):
    for j,mode in enumerate(modes[1:]):
        ax=fig.add_axes([.075+.311*j,.222-.167*i,.26,.116])
        def rank_series(m):
            t=ranks[(ranks['body']==n)&(ranks['mode']==m)]
            return t['rank_S'][t['id'].argsort()]
        x,y=rank_series('CPULong'),rank_series(mode)
        ax.axhspan(.5,8.5,color='#EDF5F8');ax.axvspan(.5,8.5,color='#FDF0E6')
        ax.add_patch(Rectangle((.5,.5),8,8,fc='#D5F0E8',ec='none'))
        ax.plot([1,32],[1,32],lw=.85,c='#889FAE',ls='--')
        col=np.where(x<=8,np.where(y<=8,teal,orange),'#90A5B5')
        ax.scatter(x,y,c=col,s=np.where(x<=8,48,28),ec='white',lw=.7,zorder=3)
        ax.set(xlim=(.5,32.5),ylim=(32.5,.5),xticks=[1,8,16,24,32],yticks=[1,8,16,24,32])
        if j==0:ax.set_ylabel(['Quad8','Crawler6'][i]+'   /   test rank',weight='bold')
        if i==1:ax.set_xlabel('C++ Long rank')
        m=s['rank'][str(n)][mode];q=m['S'];u=m['pure_mean']
        ax.set_title(['Warp Long','C++ Short','Warp Short'][j]+f"     S  {q['rho']:.2f}   {q['hit8']}/8      Pure  {u['rho']:.2f}   {u['hit8']}/8",fontsize=10,pad=7)
fig.text(.05,.012,'Gate per body and metric     ρ ≥ 0.60   and   ≥ 5/8 hits',color=dim,fontsize=11)
fig.text(.96,.012,'WARP LONG   /   FAIL                WARP SHORT   /   FAIL',ha='right',color=orange,weight='bold',fontsize=11)
fig.savefig('figures/e4_0_causal_fork_and_rank_audit.png',dpi=205)
fig.savefig('tmp/preview.png',dpi=80)
