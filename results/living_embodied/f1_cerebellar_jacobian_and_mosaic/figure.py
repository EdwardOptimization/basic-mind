from screen import read
import numpy as np,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
navy='#15334b';gray='#4f687c';red='#b93c20';teal='#067f76';blue='#3f66a4';gold='#b26b0b'
colors=[teal,blue,gold]
mpl.rcParams.update({'font.size':11,'text.color':navy,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':'#d3dfe4','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.titleweight':'bold','axes.titlecolor':navy,'xtick.major.size':0,'ytick.major.size':0})
fig,axs=plt.subplots(2,3,figsize=(18,10))
fig.subplots_adjust(top=.803,bottom=.109,left=.053,right=.975,wspace=.30,hspace=.57)
fig.text(.045,.939,'F1    /    Can a single life learn the direction of a motor response?',fontsize=22,weight='bold')
fig.text(.045,.892,'VectorJ  ·  Development only  /  8 paired seeds per arena  /  3 windows  /  16 test directions per state',fontsize=13,color=gray)
fig.text(.97,.928,'GATE 1   /   STOP',ha='right',weight='bold',color=red,fontsize=14)
fig.text(.97,.893,'Blind cohort sealed   •   n = 0',ha='right',color=red,fontsize=12)
ts=['rear','crawler','front','gain'];lab=['Rear','Mask 40','Front','Gain'];hs=['5','8','12']
def at(f,h,t,field,scope=None):
 return float(next(r[field] for r in read(f) if r['test']==t and r['H']==h and (not scope or r['scope']==scope)))
def title(a,s,sub):
 a.text(0,1.15,s,transform=a.transAxes,weight='bold',fontsize=14)
 a.text(0,1.043,sub,transform=a.transAxes,color=gray,fontsize=10.5)
def grid(a):
 a.set_axisbelow(True);a.grid(axis='y',color='#e3ebee')
a,b,c,d,e,f=axs.ravel()
title(a,'A    Unseen directions','Cosine  •  numbers at right show D (online / external), bits')
a.set_xlim(-.05,.315);a.set_ylim(-.6,5.6);a.axvline(.15,color=red,ls='--',lw=1.3);a.axvline(0,color=gray,lw=.7)
for i,r in enumerate(read('direction_gate')):
 y=5-i;v=float(r['cosine']);cl=colors[i//2]
 a.barh(y,v,color=cl,height=.46)
 a.text(max(v,0)+.005,y,f'{v:.3f}',va='center',fontsize=10)
 a.text(.214,y,f"{float(r['online']):.2f}  /  {float(r['external']):.2f}",va='center',fontsize=10.5)
a.set_yticks(range(5,-1,-1),[f'{l}  {h}' for h in hs for l in ['Rear','Mask 40']],fontsize=9.5)
a.set_xticks([0,.05,.10,.15]);a.get_xticklabels()[-1].set_color(red)
title(b,'B    Endpoint successes','P at 210 s  •  counts out of 8  /  blind comparisons unavailable')
data=np.array([[at('behavior',h,t,'success') for t in ts] for h in hs])
b.imshow(data,cmap=LinearSegmentedColormap.from_list('sea',['#eef4f6','#07766b']),vmin=0,vmax=3,aspect='auto')
for i,j in np.ndindex(data.shape):b.text(j,i,f'{int(data[i,j])} / 8',ha='center',va='center',weight='bold',color='white' if data[i,j]>1 else navy,fontsize=14)
b.set_yticks(range(3),['H = '+h for h in hs]);b.set_xticks(range(4),lab);b.spines['bottom'].set_visible(False)
title(c,'C    Rear knees across experience','P successes out of 8  •  legend gives adjacent-pair T ≤ 150 s')
times=[30,60,90,150,210]
for i,h in enumerate(hs):
 rr=[r for r in read('lives') if r['test']=='rear' and r['H']==h]
 c.plot(times,[sum(int(r['p'+str(tm)]) for r in rr) for tm in times],color=colors[i],ls=['-','--',':'][i],marker=['o','s','^'][i],lw=2.4,label=f"H {h}    {sum(int(r['T'])<=150 for r in rr)}/8")
c.set_xticks(times);c.set_yticks(range(6));c.set_ylim(-.2,5);c.set_xlabel('Seconds after injury');c.legend(frameon=False,loc='upper right',fontsize=10);grid(c)
title(d,'D    Value of the stored weights','Mean P − Z  •  paired 95% t intervals, mm/s')
title(e,'E    Repair delay','Last active tick among lifelong upright lives  •  worst case, ms')
title(f,'F    Active control latency','Slowest per-life p99 by arena  •  ms, no physics or audit cost')
for ax in (d,e,f):grid(ax);ax.set_xticks(range(4),lab)
d.axhline(0,color=gray,lw=1)
for i,h in enumerate(hs):
 x=np.arange(4)+(i-1)*.215
 lo,y,hi=[np.array([at('behavior',h,t,k) for t in ts]) for k in ['lo','PZ','hi']]
 d.errorbar(x,y,yerr=[y-lo,hi-y],fmt='o',color=colors[i],capsize=3,ms=6,lw=2)
 e.scatter(x,[at('repair',h,t,'worst','full') for t in ts],color=colors[i],s=53)
 f.bar(x,[at('behavior',h,t,'p99_ms') for t in ts],color=colors[i],width=.19)
d.set_ylim(-300,65)
e.set_yscale('log');e.set_ylim(35,52000);e.set_yticks([50,200,1000,5000,30000],['50','200','1k','5k','30k']);e.axhline(200,ls='--',color=red);e.get_yticklabels()[1].set_color(red)
f.set_ylim(0,.215);f.axhline(.2,color=red,ls='--')
f.text(.04,.76,'0  false opens or writes before injury\n0  silent action deviation\n0  disabled joint torque',transform=f.transAxes,va='top',fontsize=11.5,linespacing=1.65)
for i,h in enumerate(hs):fig.text(.053+.118*i,.032,'■  H = '+h+' ticks',color=colors[i],weight='bold')
fig.text(.975,.032,'No window cleared both arenas.  Red dashes mark the preregistered limits.',ha='right',color=gray)
fig.savefig('figures/f1_cerebellar_jacobian_and_mosaic.png',dpi=220)
fig.savefig('tmp/preview.png',dpi=75)
