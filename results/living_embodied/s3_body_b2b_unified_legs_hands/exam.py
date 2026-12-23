from selection import *
libexam=ct.CDLL('./.cache/exam.so')
controls={'intact':0,'plastic':1,'noheal':2,'noplastic':3,'wrong':4,'double':5,'off':6,'heavy':0}
def packet(seed,n,inj,extra=None):
 a=schedule(seed,n)
 if inj:
    if n<16:
        tail=a[-1500:].copy()
        tail[:,3:3+n]=np.random.default_rng(700000+seed).normal(size=(1500,n))
        a=np.vstack([a,tail])
    return a
 a=a[:1800 if n>=16 else 1950]
 for i in range(1200,1800,100):
    d=a[i,:3]
    a[i:i+100,30]=2*abs(d).argmax()+int(d.sum()<0)
 if n>=16 and extra is not None:
    assert len(extra)==8
    b=np.zeros((800,32),'f')
    for k,j in enumerate(np.random.default_rng(seed+800000).permutation(len(extra))):
        b[k*100:(k+1)*100,:3]=extra[j];b[k*100:(k+1)*100,30]=6+j
    a=np.vstack([a,b])
 return a
def run_case(body,n,d,arms,seeds,key,extra=None):
 mode=controls[key];inj=mode in (1,2)
 a=np.stack([packet(s,n,inj,extra) for s in seeds])
 jobs=np.array([[i,j,arm] for i,arm in enumerate(arms) for j in range(len(seeds))],'i')
 assert d.shape==(len(arms),72) and d.dtype==np.float32 and d.flags.c_contiguous
 assert a.dtype==np.float32 and a.flags.c_contiguous
 out=np.zeros((len(arms),len(seeds),64))
 h=np.empty((*out.shape[:2],32),'u1')
 libexam.exam(f'raw/{body}.xml'.encode(),len(jobs),n,ptr(d),ptr(a),ptr(jobs),a.shape[1],ptr(out),ptr(h),mode,int(key=='heavy'))
 assert np.isfinite(out).all()
 if inj:
    safe(out,n,1)
    assert not out[...,60].any()
 else:assert (out[...,24:27]<[24,160,24]).all(),out[...,24:27].max((0,1))
 return out,h
def release():
 validate('initial','freeze','champion','release')
 parity(json.loads(Path('results/post.json').read_text()))
def blind(replay=False):
 release()
 from sealed import bodies,directions
 d=champions();arms=[a for a,s in lines]
 for name,n in bodies.items():
    data={}
    seeds=range(9201,9217) if n>=16 else range(9101,9133)
    for key in controls:
        if key=='heavy' and n>=16:continue
        k=3 if controls[key]>=3 else 0
        data[key],data[key+'_hash']=run_case(name,n,d[k:],arms[k:],seeds,key,directions)
    for key,mode in [('cut',8),('sham',6)]:
        v,h=native(name,n,d[3:],arms[3:],seeds,mode)
        if mode==8:safe(v,n,1)
        data[key]=v;data[key+'_hash']=h
    assert np.array_equal(data['cut'][...,[16,17,20,24,26]],data['sham'][...,[16,17,20,24,26]])
    assert np.array_equal(data['plastic'][...,:2],data['noheal'][...,:2])
    archive('raw/exam_'+name+'.npz',replay,**data)
    print(name,'PASS',sum(x.shape[0]*x.shape[1] for k,x in data.items() if k.endswith('_hash')),flush=True)
if __name__=='__main__':blind()
