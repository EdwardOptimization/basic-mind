"""Full evidence without selecting any policy. Each card rebuilds and checks all fields."""
from stage122 import *
from ledger import audit
from instant import replay
from transport122 import receipt,blocknames
from concurrent.futures import ThreadPoolExecutor
def rows(pool,matrix):
    return np.stack(list(pool.map(fingerprint,matrix)))
def execute(tmp,pool,gpu,ref,g,plan,w):
    before=time.monotonic()
    observed,gd=run(gpu,g,plan,w)
    independent,rd=run(ref,g,plan,w)
    compare(observed,independent,'device versus independent')
    del independent
    alive=prefixes(observed,plan,w)
    a,t,s=observed
    spread=rows(pool,t)
    compact=audit(tmp,t,a)
    instant=replay(tmp,HERE,t[0],np.tile(g[0],(len(w),1)))
    proof=dict(stats=a,trace=spread,snap=rows(pool,s),compact=rows(pool,compact),
               instant=fingerprint(instant),raw_shape=np.array(t.shape,'i4'),alive=np.array(alive),
               inputs=np.stack([fingerprint(v) for v in (g,plan,w)]))
    return proof,compact,s,instant,t,np.array([gd,rd,time.monotonic()-before])
def main(root,spec,out):
    job=read(root/spec);device=hardware()
    assert job['stage']==122 and job['script']=='exam.py' and job['gpu'] in device[0]
    assert job['keep']==('5080' in device[0])
    assert all(sha(root/f)==digest0 for f,digest0 in job['files'].items())
    assert len(list(out.glob('*.npz')))==0
    p=lambda name:np.load(root/'inputs'/(name+'.npy'),allow_pickle=False)
    programs=p('programs');plan=p('forks')
    eq(plan,mapping())
    assert programs.shape==(SEEDS,17,K)
    tmp=out/'build';tmp.mkdir()
    local=job['keep']
    if local:
        archive=out/'records';archive.mkdir()
    start=time.monotonic()
    gpu=compile_lib(tmp,'gpu','relay');ref=compile_lib(tmp,'independent','relay')
    env=dict(device=device,request=sha(root/spec),numpy=np.__version__,
             cpus=os.cpu_count(),omp=os.environ.get('OMP_NUM_THREADS'),stage=122)
    save(out/'environment.json',env)
    print('starting peer verification',env,flush=True)
    panels=[];count=0
    with ThreadPoolExecutor(max_workers=min(8,int(env['omp']))) as pool:
        for panel,label in enumerate(PANELS):
            w=p(label);N=ROWS[panel]
            assert len(w)==NO and np.all(w[:,1]==panel) and np.all(w[:,2]==LENGTHS[panel])
            pay=moves=fields=0
            for offset,name in blocknames(panel):
                i=offset//PER
                assert i==(offset+STEP-1)//PER
                genes=programs[i,:N];world=w[offset:offset+STEP]
                proof,narrow,states,mask,t,seconds=execute(tmp,pool,gpu,ref,genes,plan[:N],world)
                if offset==0:
                    proof.update(example=t[[0,4,5],0],body=states[0,0])
                if local:receipt(archive,name,states[0],narrow,mask)
                packet(out/(name+'.npz'),**proof,seconds=seconds)
                pay+=int(proof['alive']);moves+=int(proof['stats'][:,:,3].sum())
                fields+=t.size;count+=1
                del t,proof,states,narrow,mask
                if (offset//STEP+1)%16==0:
                    print('paired blocks',count,'of 512','elapsed',round(time.monotonic()-start,1),flush=True)
            panels.append(dict(label=label,reached=pay,moves=moves,action_fields=int(fields),births=NO*N))
    assert count==512
    save(out/'result.json',dict(checked=count,panels=panels,elapsed=time.monotonic()-start))
    print('all receipts verified',count,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())

