from common import *
import gzip
m=sim(8); lib=ct.CDLL('./fork.so')
assert lib.init()==0
branches=['pre','P','N','L','R','Z','K','A_anneal']
fields='dna group seed branch start_s seconds v vxy heading_deg yaw_rad_s abs_yaw_rad_s caps since_s foot sat ou_norm gate switch dw boundary torque min_up life_min_up mean_end'.split()
checks='dna group seed health_diff health_neq storm_diff storm_neq orig_diff orig_neq clone_diff clone_neq torque time_diff freeze_neq ref_torque R_diff R_neq'.split()
def aggregate(a,ini,dur):
    for k in range(0,1500,50*dur):
        l=k+50*dur;s=a[k:l]
        avg=s[:,:10].mean(axis=0)
        opened=(s[:-1,9]*s[1:,9])>0
        changes=np.diff(s[:,10])[opened]!=0
        dw=np.linalg.norm(s[-1,16:]-(ini if k==0 else a[k-1,16:]))
        yield [(240 if br=='pre' else 270)+k//50,dur,*avg[:4],abs(s[:,3]).mean(),int(s[:,4].sum()),s[-1,5],*avg[6:10],changes.mean() if changes.size else 0,dw,s[:,11].mean(),s[:,12].max(),s[:,13].min(),s[-1,14],s[-1,15]]
def ptr(x):
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)
with open('results/forks.csv','w') as f,gzip.open('results/windows.csv.gz','wt',compresslevel=6) as wf,open('results/clone.csv','w') as cf:
    csv30=csv.writer(f);csv30.writerow(fields)
    win=csv.writer(wf);win.writerow(fields)
    audit=csv.writer(cf);audit.writerow(checks)
    profiles=[];ids=[];matches=[]
    for group,seeds,mask in [('history',list(range(101,109)),10),('main',list(range(1101,1125)),10),('left',list(range(1101,1109)),8)]:
        n=2*len(seeds)
        wx,g,z=m.weather(seeds*2,16500)
        genes=np.repeat(dna[[0,16]],len(seeds),axis=0).astype('d')
        masks=np.full(n,mask,'i')
        a=np.empty((n,8,1500,160));ini=np.empty((n,8,144));q=np.zeros((n,12));pairs=np.empty((n,1500,2))
        lib.audit(n,*map(ptr,[genes,wx,g,z,masks,a,ini,q,pairs]))
        print(group,q.max(axis=0),pairs.max(axis=(0,1)),flush=True)
        matches.append(pairs)
        for i,seed in enumerate(seeds*2):
            iden=[('E1c','E3')[i//len(seeds)],group,seed]
            audit.writerow([*iden,*q[i],pairs[i,:,0].max(),pairs[i,:,1].sum()])
            for j,br in enumerate(branches[:8 if mask==10 else 6]):
                x=a[i,j];start=ini[i,j]
                assert np.isfinite(x).all()
                csv30.writerow([*iden,br,*next(aggregate(x,start,30))])
                for dur in (1,5):
                    for row in aggregate(x,start,dur):win.writerow([*iden,br,*[f'{k:.11g}' for k in row]])
                ids.append([*iden,br]);profiles.append(x[:,[0,4,12,13]].copy())
        f.flush();cf.flush()
np.savez_compressed('results/ticks.npz',id=ids,raw=np.stack(profiles),R=np.concatenate(matches))
