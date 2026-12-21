from table import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#dce3ea','axes.labelcolor':'#42556a','xtick.color':'#415368','ytick.color':'#415368','axes.titleweight':'bold','text.color':'#152a43','xtick.major.size':0,'ytick.major.size':0})
ink='#152a43';grey='#54667c';grid='#e2e9f0'
cols=['#3264a8','#dc7733','#15877c','#9056a1','#233247']
labels=groups+['E3']
fig=plt.figure(figsize=(18,12),facecolor='#f1f5f8')
def text(x,y,s,size=10,color=ink,weight='normal',ha='left'):
 fig.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va='center')
def axes(rect):
 ax=fig.add_axes(rect);ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.8);return ax
text(.035,.958,'E5.3    |    Fixed readouts and online recovery',23,weight='bold')
text(.036,.923,'J = 18     /     MuJoCo FP64     /     330 s lives     /     24 matched seeds per DNA     /     Two independent search runs per factorial cell',12,grey)
for x,y,k,title in [(.025,.518,'A','Static feasibility  ·  30 s pure speed'),(.507,.518,'B','Individual success after 210 s'),(.025,.043,'C','Learning and retention'),(.507,.043,'D','Weight benefit and safety')]:
 fig.add_artist(FancyBboxPatch((x,y),.467,.37 if y>.5 else .452,transform=fig.transFigure,facecolor='white',edgecolor='none',boxstyle='round,pad=.004,rounding_size=.01',zorder=-1))
 top=.857 if y>.5 else .463
 text(x+.014,top,k,14,'#16877c','bold');text(x+.038,top,title,15,weight='bold')
a=axes([.073,.599,.401,.2])
x=np.arange(4)
names=['front','rear','crawler40','crawler32']
for i,(bar,col) in enumerate([('Gate open','#216d75'),('Original gate','#8eb9be'),('Online '+leader,cols[groups.index(leader)])]):
 vals=[];notes=[]
 for t in names:
  if i<2:
   q=oracle(t,['pure','gated'][i]);vals.append(q['mean']);notes.append(str(q['success'])+'/8')
  else:
   q=mask(leader,int(t[-2:])) if 'crawler' in t else grp(leader,t)
   vals.append(q['P']);notes.append(str(q['success'])+'/'+str(q['n']))
 bars=a.bar(x+(i-1)*.26,vals,.235,color=col,label=bar)
 a.bar_label(bars,labels=notes,padding=3,fontsize=8)
a.axhline(40,ls=':',lw=1,c=ink);a.set_ylim(min(-5,a.get_ylim()[0]),410)
a.set_xticks(x,['Front','Rear','C6 · 40','C6 · 32']);a.set_ylabel('Mean speed (mm/s)');a.legend(ncol=3,frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.18))
text(.044,.548,'Success counts above bars. Calibration and validation use different seeds and starting states.',9.5,grey)
b=axes([.554,.599,.399,.2])
for i,g in enumerate(labels):
 rates=[100*grp(g,t)['rate'] for t in tests]
 b.bar(x+(i-2)*.16,rates,.144,color=cols[i],label=g)
 if g!='E3':
  for r in (1,2):b.scatter(x+(i-2)*.16,[100*grp(g+f'_r{r}',t)['rate'] for t in tests],c='white',edgecolor=cols[i],lw=1.2,s=22,zorder=4)
b.set_ylim(0,105);b.set_ylabel('Success (%)');b.set_xticks(x,['Front','Rear','Gain','Crawler6']);b.axhline(62.5,c=grey,ls='--',lw=1)
b.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.18),frameon=False,fontsize=9,columnspacing=1.1)
text(.525,.548,'Bars average runs. Dots show each DNA. Dashed line marks 15/24. Falls count as failures.',9.5,grey)
for p,t in enumerate(tests[:2]):
 c=axes([.066+.216*p,.231,.19,.171]);tp=[30,60,90,150,210]
 c.set_title(['Front knees','Rear knees'][p],fontsize=11)
 c.axvspan(150,210,color='#eff3f7')
 for g,col in zip(labels,cols):
  yy=[100*curve(g,t,j)['success']/curve(g,t,j)['n'] for j in tp]
  c.plot(tp,yy,color=col,lw=1.9,marker='o',ms=4,ls='--' if g=='E3' else '-')
 c.set_ylim(-3,103);c.set_xticks(tp);c.set_xlabel('Exposure (s)')
 if p==0:c.set_ylabel('Probe success (%)')
text(.046,.161,'Held at 210 s  /  successful at 150 s',10,weight='bold')
for j,title in enumerate(['','Front','Rear']):text(.06,.136-.029*j,title,9,grey)
for i,g in enumerate(labels):
 xx=.146+i*.074;text(xx,.136,g,9.4,cols[i],'bold','center')
 for j,t in enumerate(tests[:2]):
  v=curve(g,t);text(xx,.107-.029*j,f"{v['held']}/{v['at150']}" if v['at150'] else '—',10,ink,ha='center')
text(.529,.420,'P − Z by condition (mm/s)',10,weight='bold');text(.76,.420,'Worst repair (ms)',10,weight='bold');text(.904,.420,'p99 (ms)',10,weight='bold')
for j,title in enumerate(['Front','Rear','Gain','C6','All','Upright','Active']):
 text([.618,.653,.688,.723,.784,.847,.925][j],.389,title,9,grey,ha='center')
for i,g in enumerate(labels+controls[1:]):
 y=.355-.036*i;text(.527,y,g,9.2,(cols+[grey,grey])[i],'bold')
 for j,t in enumerate(tests):
  val=grp(g,t)['PZ'];xx=.618+.035*j
  fig.add_artist(plt.Rectangle((xx-.0167,y-.016),.0334,.032,facecolor=('#12887c' if val>=0 else '#d57536'),alpha=.08+.5*min(abs(val)/110,1),transform=fig.transFigure))
  text(xx,y,f'{val:.1f}',9.2,ink,ha='center')
 v=safety(g)
 for xx,z in zip([.784,.847],[v['max_ms'],v['up_ms']]):text(xx,y,str(z),10,'#ad452a' if z>200 else '#127668','bold','center')
 text(.925,y,f"{v['max99']:.4f}" if v['max99'] else '—',10,ink,ha='center')
text(.527,.075,'Repair limit 200 ms. Active p99 is the maximum per life. A dash means no active ticks.',9.5,grey)
fig.savefig('figures/e5_3_nodepert_and_consolidation.png',dpi=185)
