"""Six panels from locked tables, with one descriptive dispersion interval."""
import runtime
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
from lettering import chinese
ink='#153048'
sub='#516577'
pale='#dae4e8'
palette=['#315178','#b88113','#008981','#c64c38']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                     'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':pale,'xtick.major.size':0,
                     'ytick.major.size':0,'axes.axisbelow':True,'axes.labelpad':7})
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))

def values(source,metric,**keys):
    return np.array([float(r[metric]) for r in source if all(r[k]==v for k,v in keys.items())])
def main():
    evo=rows('evolution')
    unit=rows('unit_scaling')
    body=rows('imitation_by_morphology')
    phase=rows('imitation_by_phase')
    scale=rows('cross_scale_summary')
    tests=rows('paired_holm')
    paired=rows('paired_seeds')
    fig=plt.figure(figsize=(15.4,9.45))
    chinese(fig,.041,.941,'跨形态与跨尺度模仿',23,weight=1.15)
    fig.text(.042,.889,'S2-I1b    /    StreamDNA   252 B      •      75 PGPE generations      •      32 paired seeds   ×   5 arenas',fontsize=11,color=sub)
    for j,lab in enumerate(('A    AbsBrain   /   AbsK','B    AbsBrain   /   RelK','C    RelBrain    /   AbsK','D    RelBrain    /   RelK')):
        x=.625+j%2*.18
        y=.946-j//2*.045
        fig.add_artist(Line2D([x,x+.015],[y,y],color=palette[j],lw=4,transform=fig.transFigure))
        fig.text(x+.024,y,lab,fontsize=10,weight='bold',va='center',color=palette[j])
    def rule(y):fig.add_artist(Line2D([.042,.968],[y,y],lw=.8,color=pale,transform=fig.transFigure))
    rule(.86)
    rule(.454)
    rule(.059)
    def panel(j,label,desc):
        i=j%3
        x=.042+i*.318
        y=.813-(j//3)*.397
        fig.text(x,y,'0'+str(j+1),va='center',color='#008981',size=12,weight='bold')
        chinese(fig,x+.026,y,label,14,weight=1.12)
        if j in (2,3,4,5):
            chinese(fig,x,y-.036,'相对通过率' if j==4 else '方向余弦',10,sub)
            desc=desc[desc.index('/'):]
            xdesc=x+.057 if j==4 else x+.046
        else:xdesc=x
        fig.text(xdesc,y-.037,desc,va='center',color=sub,size=9.5)
        ax=fig.add_axes([x+.036,y-.29,.247,.218])
        ax.grid(axis='y',color=pale,lw=.75)
        ax.tick_params(pad=6)
        return ax
    ax=panel(0,'尺度误差','Teacher only   /   relative L2 of f   /   ticks 1–255')
    xx=np.arange(3)
    for i,a in enumerate('AC'):
        for j,k in enumerate(['0.1','10.0']):
            v=[values(unit,'after_first',stage='pre',arm=a,n=n,group='teacher_f',factor=k).item() for n in ['6','8','12']]
            ax.scatter(xx+(i-.5)*.22+(j-.5)*.08,v,marker=['o','^'][j],s=54,color=palette[i*2],zorder=4)
    ax.set_yscale('log')
    ax.minorticks_off()
    ax.set_ylim(1e-6,7)
    ax.set_yticks([1e-6,1e-4,1e-2,1],['0.0001%','0.01%','1%','100%'])
    ax.set_xticks(xx,['6 ch','8 ch','12 ch'])
    ax.axhline(.02,color=sub,lw=1,ls='--')
    ax.text(2.29,.033,'2%',ha='right',fontsize=9)
    ax.set_xlim(-.36,2.36)
    ax.set_xlabel('●  0.1×       ▲  10×       A = B,  C = D')
    ax=panel(1,'进化曲线','2U + 2K   /   K differs across objectives')
    for a,c in zip('ABCD',palette):
        y=values(evo,'mean',arm=a).reshape(75,2)
        ax.plot(np.arange(1,76),y.mean(1),lw=1.65,color=c)
    ax.set_xlim(1,75)
    ax.set_xticks([1,15,30,45,60,75])
    ax.set_xlabel('PGPE generation')
    ax=panel(2,'跨形态模仿','Direction cosine   /   1×   /   all 8 clips')
    for i,(a,c) in enumerate(zip('ABCD',palette)):
        y=[values(body,'imit_cos',group=a,morphology=b).item() for b in ['Quad8','Crawler6','Hex12']]
        ax.bar(xx+(i-1.5)*.19,y,width=.17,color=c)
    ax.axhline(0,color=sub,lw=.7)
    ax.set_xticks(xx,['Quad8','Crawler6','Hex12'])
    ax.set_xlabel('3 arenas                 1 arena                 1 arena')
    ax=panel(3,'受伤与修复','Direction cosine   /   first and last 40 s')
    for j,h in enumerate(['injured','repaired']):
        for i,(a,c) in enumerate(zip('ABCD',palette)):
            y=values(phase,'imit_cos',group=a,morphology='All',phase=h).item()
            ax.bar(i+(j-.5)*.36,y,width=.32,color=c,alpha=[.43,1][j])
    ax.axhline(0,color=sub,lw=.7)
    ax.set_xticks(range(4),list('ABCD'))
    ax.set_xlabel('Left    injured           Right    repaired')
    ax=panel(4,'跨尺度模仿','Relative pass rate   /   scaled in life and probe')
    for a,c in zip('AD',palette[::3]):
        y=[values(scale,'imit_rel_pass',group=a+s,morphology='All').item() for s in ['-HalfScale','','-DoubleScale']]
        ax.plot(xx,y,marker='o',ms=7,lw=2,color=c)
    ax.set_xticks(xx,['0.5×','1×','2×'])
    ax.set_xlim(-.22,2.22)
    ax.set_ylim(bottom=0,top=max(.01,ax.get_ylim()[1]*1.1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('Teacher scale')
    ax=panel(5,'配对效应','Direction cosine   /   median and seed quartiles')
    a,b,c,d,_,dp,_,dw,ah,dh,ag,dg=[values(paired,'imit_cos',group=g) for g in ['A','B','C','D','A-NoPlastic','D-NoPlastic','A-WrongDemo','D-WrongDemo','A-HalfScale','D-HalfScale','A-DoubleScale','D-DoubleScale']]
    diffs=[(c+d-(a+b))/2,(b+d-(a+c))/2,((d-c)-(b-a))/2,d-a,d-dp,d-dw,dh-ah,dg-ag]
    tests=[r for r in tests if r['metric']=='imit_cos']
    ax.set_position([.042+2*.318+.074,.416-.29,.21,.218])
    ax.axvline(0,lw=1,ls='--',color=sub)
    for j,(v,k) in enumerate(zip(diffs,[0,1,2,5,7,8,9,10])):
        lo,m,hi=np.percentile(v,[25,50,75])
        assert m==float(tests[k]['median_delta'])
        c=palette[3] if int(tests[k]['reject']) else palette[0]
        ax.plot([lo,hi],[j,j],lw=2.4,color=c)
        ax.scatter(m,j,s=43,color=c,zorder=4)
    ax.set_yticks(range(8),['RelBrain','RelK','Interaction','D − A','D − D / NP','D − D / WD','0.5×   D − A','2×   D − A'],fontsize=9)
    ax.set_ylim(7.55,-.55)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel('Red    Holm P ≤ 0.05   /   120 tests')
    fig.text(.042,.026,'FP64   •   cone = 1   •   Newton 12        |        NP    NoPlastic        WD    WrongDemo        |        Relative pass    cosine ≥ 0.50,   relative error ≤ 0.75,   upright for 10 s',size=9.5,color=sub)
    fig.savefig('figures/s2i1b_cross_morph_relmatch.png',dpi=320)
    fig.savefig('tmp/review.png',dpi=100)
if __name__=='__main__':main()
