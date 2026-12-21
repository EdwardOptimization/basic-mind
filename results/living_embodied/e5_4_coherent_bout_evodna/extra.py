from analyze import *
def extras():
 data=read('validation')
 bad=[];life=read('individual')
 for r in life:
  if int(r['prefix_up'])==0 or int(r['awake']) or int(r['storm']) or int(r['timeout']) or float(r['p99'])>=.2 or float(r['all99'])>=.2 and int(r['active'])==0:
   bad.append(r)
 if bad:save('safety_exceptions',bad)
 out=[]
 for a in tags+matched:
  mode,g=encode(a)
  for t in tests:
   x=[r for r in data if r['arm']==a and r['test']==t and r['branch']=='live' and int(r['start']) in (60,90,120,150,180,210,240)]
   assert len(x)==24*7
   for seed in range(3201,3225):
    z=[r for r in x if int(r['seed'])==seed]
    def period(rows):
     n=sum(int(y['active']) for y in rows)
     return sum(float(y['sigma_sum']) for y in rows)/n if n else None
    end=z[-1]
    out.append(dict(arm=a,test=t,seed=seed,mask=end['mask'],ticks=sum(int(y['active']) for y in z),pairs=int(end['pairs']),captures=int(end['captures']),returns=int(end['returns']),stops=int(end['stops']),sigma0=float(g[13]),early=period(z[:2]),late=period(z[-2:]),anchor_l1=float(next(r for r in data if r['arm']==a and r['test']==t and int(r['seed'])==seed and r['branch']=='P' and r['start']=='270')['w_l1'])))
 save('exposure210',out)
 extra=[]
 for a in tags+matched:
  for t in tests:
   z=[r for r in out if r['arm']==a and r['test']==t]
   valid=[r for r in z if r['early'] is not None and r['late'] is not None]
   extra.append(dict(arm=a,test=t,active_median=np.median([r['ticks'] for r in z]),pairs_median=np.median([r['pairs'] for r in z]),pairs_mean=mean(z,'pairs'),captures=total(z,'captures'),returns=total(z,'returns'),stops=total(z,'stops'),paired_sigma=len(valid),early=mean(valid,'early') if valid else None,late=mean(valid,'late') if valid else None,zero_read=sum(r['anchor_l1']==0 for r in z)))
 save('mechanism210',extra)
if __name__=='__main__':extras()
