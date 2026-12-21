import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mt
import numpy as np,json,csv
from analyze import R,names,read,scores,rank
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#a9b8c6','axes.labelcolor':'#334861','text.color':'#182e44','xtick.color':'#42566a','ytick.color':'#42566a','axes.titleweight':'bold','axes.titlelocation':'left'})
colors=['#166799','#d76825','#0c8a74','#834ba7']
fig=plt.figure(figsize=(17,14),facecolor='#f7f9fb')
grid=fig.add_gridspec(4,4,left=.066,right=.975,top=.905,bottom=.066,wspace=.33,hspace=.53,height_ratios=[1.1,1,1,1.1])
fig.text(.065,.959,'E4.0g    |    Physical drift and ranking fidelity',size=23,weight='bold')
fig.text(.066,.932,'RTX 5080  /  MuJoCo Warp 4.2.0      •      Four fixed open-loop traces      •      32 locked candidates per body      •      C++ 330 s reference',size=12)
s=json.load(open(R/'summary.json'))
def axes(row,col,title):
 ax=fig.add_subplot(grid[row,col]);ax.set_title(title,pad=9,fontsize=12)
 ax.set_axisbelow(True);ax.grid(True,color='#e2e8ef',linewidth=.6);return ax
for j,n in enumerate([8,6]):
 name={8:'Quad8',6:'Crawler6'}[n]
 r=np.load(R/f'cpp{n}.npy')[:,:,4*n+24:]
 for l,p in enumerate([slice(0,n+7),slice(n+7,2*n+13)]):
  ax=axes(0,2*j+l,name+'   /   '+['max |Δqpos|','max |Δqvel|'][l])
  for idx,v in enumerate(['orig','tol']):
   g=np.load(R/f'{v}{n}.npy')
   for m in [0,1]:
    y=abs(g[m,:,p]-r[m,:,p]).max(1)
    ax.loglog(np.arange(1,6001)*.005,y,color=colors[m],ls=[':','-'][idx],lw=1.05,alpha=.95 if idx else .77,label=['healthy','injured'][m]+[' / default',' / aligned'][idx])
  ax.set_xticks([.005,.02,.1,1,5,30],['.005','.02','.1','1','5','30']);ax.set_xlabel('Time (s)')
  ax.yaxis.set_major_locator(mt.LogLocator(numticks=6));ax.minorticks_off()
  if j+l==0:ax.legend(fontsize=7.8,loc='upper left',framealpha=.9)
 for col,(method,title) in enumerate(zip(['Fixed','Multi','Shoot','Combo'],['Fixed 8','MultiSeed 32','MultiShoot 8','Combo 32'])):
  ax=axes(1+j,col,name+'  /  '+title)
  ax._left_title.set_fontsize(10)
  a=rank(scores(read('CPU',n))['S']);b=rank(scores(read(method,n))['S'])
  mask=(a<=8)&(b<=8)
  ax.axvspan(.5,8.5,color='#eaf1fa');ax.axhspan(.5,8.5,color='#e4f4ef',alpha=.8)
  ax.plot([1,32],[1,32],color='#a8b5c2',lw=.9,ls='--')
  ax.scatter(a,b,s=34,c=np.where(mask,'#078266',np.where(a<=8,'#cd5227','#3a739e')),edgecolor='white',lw=.6)
  ax.set(xlim=(.5,32.5),ylim=(32.5,.5),xticks=[1,8,16,24,32],yticks=[1,8,16,24,32],xlabel='C++ rank (S)',ylabel='Warp rank (S)' if col==0 else None)
  f=next(x for x in s['metrics'] if x['name']==method and x['metric']=='S' and x['n']==n)
  ax.text(1.,1.04,'ρ %.3f   |   %d/8'%(f['rho'],mask.sum()),ha='right',transform=ax.transAxes,fontsize=8.7,weight='bold')
ax=axes(3,slice(0,2),'Top-8 recovered    /    default vs aligned tolerance and segmentation')
x=np.arange(5)
for j,(n,k) in enumerate([(8,'pure_mean'),(8,'S'),(6,'pure_mean'),(6,'S')]):
 vals=[next(r['hit8'] for r in s['metrics'] if r['n']==n and r['metric']==k and r['name']==m) for m in ['Baseline','Fixed','Multi','Shoot','Combo']]
 ax.bar(x+.19*(j-1.5),vals,width=.18,color=colors[j],label=('Quad8' if n==8 else 'Crawler6')+' '+k)
ax.axhline(5,color='#b54730',ls='--',lw=1.2)
ax.set(ylim=(0,8),yticks=[0,2,4,5,6,8],xticks=x,xticklabels=['Default 8','Fixed 8','Multi 32','Shoot 8','Combo 32'],ylabel='Hits out of 8')
ax.legend(ncol=2,fontsize=8,loc='upper right')
ax=axes(3,slice(2,4),'Same input, 128 replicas    /    unique states at 30 s')
for j,(n,k) in enumerate([(8,0),(8,10),(6,0),(6,10)]):
 vals=[int(next(r['unique'] for r in s['duplicates'] if int(r['n'])==n and int(r['mask'])==k and int(r['flag'])==m and int(r['step'])==6000)) for m in [0,1,2,4,7]]
 ax.bar(x+.19*(j-1.5),vals,width=.18,color=colors[j],label=('Quad8' if n==8 else 'Crawler6')+(' injured' if k else ' healthy'))
ax.set(ylim=(0,174),yticks=[1,32,64,96,128],xticks=x,xticklabels=['Default','Contacts','Constraints','Atomics','All'],ylabel='Distinct (qpos, qvel)')
ax.legend(ncol=2,fontsize=8,loc='upper right')
fig.text(.066,.019,'Ranks: green = recovered top 8, orange = missed top 8.    Release requires ρ ≥ 0.60 and ≥ 5/8 on both scores and both bodies.    Aligned tolerance = 1e−8.',size=11)
fig.savefig('figures/e4_0g_gpu_warp_diagnosis.png',dpi=155)
