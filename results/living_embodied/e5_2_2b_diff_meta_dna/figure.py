from analyze import read,tests,names
import numpy as np
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
def render():
    s=json.loads(Path('results/summary.json').read_text())
    groups={(r['arm'],r['test']):r for r in s['groups']}
    curves={(a,k):[r for r in s['curves'] if (r['arm'],r['test'])==(a,k)] for a in names[:4] for k in tests[:2]}
    navy='#172d43';sub='#466071';grid='#dbe4e8';blue='#4276b7';green='#008272';orange='#d37822';purple='#7859a0'
    palette=[blue,green,orange,purple];markers=['o','s','^','D']
    labels=['2B zero-shot','2B calibrated','Random 2B calibrated','E3  (208 B)']
    scen=['Front','Rear','Gain','Crawler6']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':navy,'axes.labelcolor':sub,'xtick.color':sub,
                         'ytick.color':sub,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grid,'axes.axisbelow':True})
    fig=plt.figure(figsize=(16,10.8),facecolor='#f7f9fa')
    fig.text(.045,.947,'E5.2    /    Does differentiable meta-learning transfer?',fontsize=23,weight='bold')
    fig.text(.045,.913,'2,648 B per rule     •     24 paired seeds per condition     •     330 s per life     •     MuJoCo 4.2, FP64',color=sub,fontsize=13)
    handles=[Line2D([0],[0],color=c,lw=2.5,marker=m,ms=6,label=name) for c,m,name in zip(palette,markers,labels)]
    fig.legend(handles=handles,ncol=4,frameon=False,loc='upper left',bbox_to_anchor=(.038,.904),columnspacing=2.7)
    def title(x,y,letter,title,desc):
        fig.text(x,y,letter,weight='bold',fontsize=13,color='white',bbox=dict(boxstyle='round,pad=.24',facecolor=navy,edgecolor='none'))
        fig.text(x+.029,y,title,weight='bold',fontsize=15)
        fig.text(x,y-.027,desc,fontsize=10.5,color=sub)
    def ax(box):
        a=fig.add_axes(box,facecolor='#f7f9fa')
        a.grid(axis='y',color=grid,linewidth=.85)
        a.tick_params(length=0,pad=7)
        return a
    title(.045,.817,'A','Pure-read progress in the proxy','Mean of 100 updates per point. Each fork lasts 12 ticks with OU switched off.')
    a=ax([.085,.532,.231,.214])
    trends=[r for r in read('bptt_trends') if r['n']=='0']
    for j,(k,col) in enumerate(zip([32,64,96],['#12405b','#278695','#78aeb0'])):
        y=[1000*float(r['pure'+str(k)]) for r in trends]
        a.plot(np.arange(100,1201,100),y,lw=2.3,color=col)
        a.text(1240,y[-1],str(k)+' ticks',va='center',fontsize=9.5,color=col,weight='bold')
    a.set_xlim(80,1220);a.set_xticks([100,400,800,1200]);a.set_xlabel('AdamW update');a.set_ylabel('Progress (mm/s)')
    a.set_ylim(70,170)
    fig.text(.378,.726,'Holdout R²',fontsize=11,weight='bold')
    data=s['world'];tab=fig.add_axes([.372,.537,.118,.175]);tab.set_axis_off()
    for x,label in [(.01,'Body'),(.60,'State'),(.94,'Speed')]:tab.text(x,.9,label,ha='left' if x<.1 else 'right',size=9,color=sub)
    for j,r in enumerate(data):
        y=.72-.18*j
        tab.text(.01,y,('Q8' if r['n']==8 else 'C6')+' / '+str(int(r['horizon'])),fontsize=9)
        for x,key in [(.6,'physical_r2'),(.94,'progress_r2')]:
            tab.text(x,y,f'{r[key]:.2f}',ha='right',size=10,color=navy if j%2==0 else '#9a5919')
    tab.text(.01,-.06,'1 or 20 ticks, open loop',fontsize=9,color=sub)
    title(.528,.817,'B','Native success after 210 seconds','Whole life and probe upright, ≥40 mm/s and at least one target capture.')
    b=ax([.565,.532,.39,.214])
    for i,arm in enumerate(names[:4]):
        rect=b.bar(np.arange(4)+.195*(i-1.5),[groups[arm,k]['success'] for k in tests],width=.168,color=palette[i])
        b.bar_label(rect,padding=3,fontsize=9.5)
    b.set_xticks(range(4),scen);b.set_ylim(0,27);b.set_yticks([0,6,12,15,18,24]);b.set_ylabel('Successful lives / 24')
    b.axhline(15,color=sub,lw=1,ls=(0,(3,3)));b.text(.99,.95,'Dashed line = 15 of 24',ha='right',va='top',transform=b.transAxes,color=sub,fontsize=9)
    title(.045,.415,'C','When does success persist?','Curves show individual probe counts. Below each plot, T ≤ 150 s requires consecutive hits.')
    for j,k in enumerate(tests[:2]):
        x=.083+.224*j
        a=ax([x,.15,.175,.193]);a.set_title(scen[j]+' knees',fontsize=11,color=navy)
        for i,arm in enumerate(names[:4]):
            r=curves[arm,k]
            a.plot([v['t'] for v in r],[v['hits'] for v in r],marker=markers[i],ms=5,color=palette[i],lw=1.9)
        a.set_xlim(20,220);a.set_ylim(0,24);a.set_xticks([30,60,90,150,210]);a.set_yticks([0,6,12,18,24]);a.set_xlabel('Seconds after damage')
        if not j:a.set_ylabel('Successful lives / 24')
        fig.text(x,.071,'T ≤ 150',fontsize=10,color=sub)
        for i,arm in enumerate(names[:4]):
            fig.text(x+.061+.028*i,.071,str(groups[arm,k]['stable']),color=palette[i],weight='bold',fontsize=11)
    title(.528,.415,'D','Weight contribution and controller latency','P − Z compares paired forks. Latency is the largest single-life active p99 per arm.')
    d=ax([.562,.15,.222,.193]);d.axhline(0,color=sub,lw=.9)
    for i,arm in enumerate(names[:4]):
        ys=[groups[arm,k]['PZ'] for k in tests]
        d.scatter(np.arange(4)+.15*(i-1.5),ys,marker=markers[i],s=47,c=palette[i],zorder=3)
    d.set_xticks(range(4),scen,fontsize=10);d.set_ylabel('Mean P − Z (mm/s)');d.set_xlim(-.48,3.48);d.margins(y=.22)
    lat=ax([.827,.15,.13,.193])
    heights=[s['gates'][arm]['p99']*1000 for arm in names[:4]]
    bars=lat.bar(range(4),heights,color=palette,width=.68)
    lat.bar_label(bars,fmt='%.1f',fontsize=9,padding=2)
    lat.set_xticks([]);lat.set_ylim(0,max(220,max(heights)*1.2));lat.set_yticks([0,50,100,150,200]);lat.set_title('p99 (µs)',fontsize=11,color=navy)
    lat.axhline(200,ls='--',color='#b1463f',lw=1.4)
    fig.text(.528,.071,'P = learned weights, Z = weights zeroed. Both forks disable exploration and updates.',fontsize=10,color=sub)
    dec=s['decision']
    fig.text(.045,.023,f"Calibrated vs random    •    {dec['primary']['net']:+d} successes across four conditions    •    paired one-sided p = {dec['primary']['p']:.4g}    •    Hard safety: "+('pass' if s['gates'][names[1]]['safety'] else 'fail'),fontsize=11,weight='bold',color=navy)
    fig.savefig('figures/e5_2_2b_diff_meta_dna.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':render()
