import numpy as np,csv,lzma,json,hashlib
def mx(x):return abs(x).max(1)
def norm(x):return np.linalg.norm(x,axis=1)
def quat(q):return q[:,3:7]/norm(q[:,3:7])[:,None]
def first(b):return int(np.argmax(b)+1) if b.any() else None
def table(name,rows):
 with open('results/'+name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rows=[];stats=[]
with lzma.open('results/open.csv.xz','wt',preset=3) as f:
 f.write('body,variant,mask,step,qpos,qvel,com_z_abs,angle_deg,ncon_cpu,ncon_gpu,tau_good_abs,tau_dead_abs,speed_abs_mm_s,local_qpos,local_qvel,twin_qpos,twin_qvel\n')
 for n in (6,8):
  ref=np.load(f'results/cpp{n}.npy')
  for variant in ['orig','tol','contact','jac']:
   x=np.load(f'results/{variant}{n}.npy').astype('d')
   same=np.array_equal(x,np.load(f'results/orig{n}.npy'))
   for i,mask in enumerate([0,10]):
    p=ref[i,:,4*n+24:]
    g=x[i,:,:-1]
    Q=slice(0,n+7);V=slice(n+7,2*n+13);T=slice(2*n+13,3*n+13)
    dead=(mask>>np.arange(n))&1>0
    assert not g[:,T][:,dead].any() and not p[:,T][:,dead].any()
    d=p-g
    q=mx(d[:,Q]);v=mx(d[:,V])
    local=p-x[4+i,:,:-1];twin=g-x[i+2,:,:-1]
    lq,lv,tq,tv=map(mx,[local[:,Q],local[:,V],twin[:,Q],twin[:,V]])
    z=abs(d[:,-4]);ang=np.rad2deg(2*np.arccos(abs((quat(p)*quat(g)).sum(1)).clip(0,1)))
    good=mx(d[:,T][:,~dead])
    speed=lambda a:norm(a[:,V][:,:2])*1000
    sc,sg=speed(p),speed(g)
    def approach(a):
     target=ref[i,:,4*n+22:4*n+24]
     old=np.vstack([np.zeros((1,2)),a[:-1,:2]])
     return 200000*(norm(target-old)-norm(target-a[:,:2]))
    ac,ag=approach(p),approach(g)
    for j,r in enumerate(zip(q,v,z,ang,p[:,-3],g[:,-3],good,np.zeros(len(q)),abs(sc-sg),lq,lv,tq,tv)):
     f.write(f'{n},{variant},{mask},{j+1},'+','.join('%.8g'%a for a in r)+'\n')
    stats.append(dict(n=n,variant=variant,mask=mask,identical_to_orig=same,first_contact=first(p[:,-3]>0),first_ncon_diff=first(d[:,-3]!=0),first_q1e3=first(q>1e-3),first_twin1e3=first(tq>1e-3),local_v_p99=np.quantile(lv,.99),local_v_max=lv.max(),local_v_free=np.median(lv[(p[:,-2]==0)&(x[4+i,:,-3]==0)]),local_v_contact=np.median(lv[p[:,-3]>0]),local_contact_diff=int((local[:,-3]!=0).sum()),local_tau_max=mx(local[:,T]).max(),ncon_diff=int((d[:,-3]!=0).sum()),speed_cpu=sc.mean(),speed_gpu=sg.mean(),approach_cpu=ac.mean(),approach_gpu=ag.mean(),tau_dead_max=0,twin30=tq[-1],q30=q[-1],v30=v[-1]))
    for k in [1,4,200,1000,2000,6000]:
     j=k-1
     rows.append(dict(n=n,variant=variant,mask=mask,step=k,qpos=q[j],qvel=v[j],com_z_cpu=p[j,-4],com_z_gpu=g[j,-4],com_z_abs=z[j],angle_deg=ang[j],ncon_cpu=p[j,-3],ncon_gpu=g[j,-3],tau_cpu=json.dumps(p[j,T].tolist()),tau_gpu=json.dumps(g[j,T].tolist()),tau_good_abs=good[j],tau_dead_abs=0,speed_cpu=sc[j],speed_gpu=sg[j],speed_diff=sg[j]-sc[j],approach_diff=ag[j]-ac[j],local_qpos=lq[j],local_qvel=lv[j],twin_qpos=tq[j],twin_qvel=tv[j]))
table('checkpoints',rows);table('open_stats',stats)
for r in stats:print(r)
