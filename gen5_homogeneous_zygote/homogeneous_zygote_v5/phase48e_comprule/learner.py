"""Paired CPU BPTT. No access to evaluation tapes, selected outputs, or hand weights while learning."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import os
import signal
import traceback
import time
from guard import single_blas
single_blas()
import numpy as np
import torch
from torch.nn import functional as F
from learning import (P,LAYERS,COURSE,SH,IN,OUT,age,initial,update,quant,log_row,LOG_COLUMNS,
                      csv_text,save,deposited,exclusive)

def bind(w):
    pieces=w.split([o*(i+1) for o,i in LAYERS])
    return [(a[:o*i].view(o,i),a[o*i:]) for a,(o,i) in zip(pieces,LAYERS)]

def shape(n):
    k=int(np.sqrt(n))
    assert k*k==n
    indices=[]
    for i in range(n):
        indices.extend((i-1 if i%k else n,i+1 if i%k<k-1 else n,i-k if i>=k else n,i+k if i+k<n else n))
    pick=torch.tensor(indices,dtype=torch.long)
    return pick,(pick==n).double().reshape(1,n,4)

def step(params,x,s,geo):
    (w1,b1),(w2,b2),(w3,b3)=params
    B,n,d=x.shape
    addresses,border=geo
    m=torch.cat((x[:,:,5:9],x.new_zeros((B,1,4))),dim=1)
    neighbours=m.index_select(1,addresses).reshape(B,n,16)
    local=torch.cat((x,neighbours,border.expand(B,-1,-1)),dim=2)
    inputs=torch.cat((local.unsqueeze(2).expand(-1,-1,2,-1),s[:,None,:,:].expand(-1,n,-1,-1)),dim=3)
    h=torch.relu(F.linear(inputs.reshape(-1,40),w1,b1))
    h=torch.relu(F.linear(h,w2,b2))
    y=F.linear(h,w3,b3).view(B,n,2,11)
    next_x=torch.clamp(x+.5*(y[:,:,0,:10]+y[:,:,1,:10]),-1.,1.)
    a=torch.clamp(y[:,:,:,10],-8.,8.).mean(1)
    return next_x,a,a[:,1]-a[:,0]

def ports(s):
    # input 14 to public side-specific 2x10
    out=np.empty(s.shape[:-1]+(2,10),dtype='<f8')
    for q in range(2):
        out[...,q,:4]=s[...,4*q:4*q+4]
        out[...,q,4:6]=s[...,8:10]
        out[...,q,6]=2*q-1
        out[...,q,7]=s[...,10+q]
        out[...,q,8:]=s[...,12:]
    return torch.from_numpy(out)

def parity(path):
    stimuli=np.fromfile(path/'stimuli.bin','<f8').reshape(32,14)
    raw=np.fromfile(path/'synthetic.bin','i1').reshape(2,P)
    expected=np.fromfile(path/'parity.bin','<f8')
    s=ports(stimuli)
    p=0
    bygrid=[]
    for k in (1,2,3,4,6):
        n=k*k
        geo=shape(n)
        for o,buf in enumerate(raw):
            w=bind(torch.tensor(buf,dtype=torch.double)/16.)
            x=torch.zeros((1,n,10),dtype=torch.double)
            maximum=0.
            for t in range(32):
                x,a,d=step(w,x,s[t:t+1],geo)
                values=torch.cat((x.reshape(-1),a.reshape(-1),d)).numpy()
                delta=np.abs(values-expected[p:p+len(values)])
                assert np.isfinite(delta).all() and np.max(delta)<1e-6,(k,o,t,np.max(delta))
                maximum=max(maximum,float(np.max(delta)))
                p+=len(values)
            bygrid.append(dict(k=k,fixture=o,max_abs=maximum))
    assert p==len(expected)
    exclusive(path/'parity.json',dict(torch=str(torch.__version__),steps=32,by_grid=bygrid,eps=1e-6))

def inputs():
    root=OUT/'train'
    result={}
    for n,m in COURSE:
        def read_file(f,dimensions):
            return ports(np.fromfile(root/f'N{n}M{m}_{f}.f64','<f8').reshape(dimensions))
        result[n,m]=(read_file('demo',(512,age(m),14)),read_file('query',(512,2,8,14)),
                     read_file('avert',(512,2,2,14)),shape(n))
    return result
def forward(params,geo,demo,q,av,n):
    # Complete age-matched BPTT, no truncated or detached hidden states.
    x=torch.zeros((16,n,10),dtype=torch.float64)
    for s in demo.unbind(1):x=step(params,x,s,geo)[0]
    x=x[:,None].expand(-1,2,-1,-1).reshape(32,n,10)
    def score(state,tape):
        drives=[]
        for s in tape.reshape(32,-1,2,10).unbind(1):
            state,_,d=step(params,state,s,geo)
            drives.append(d)
        return torch.stack(drives,0).mean(0).view(16,2)
    return torch.cat((score(x,q),score(x,av)),dim=1)

def train(arm,c,prepared,batch):
    assert torch.get_num_threads()==1 and torch.is_grad_enabled()
    folder=OUT/'train'/arm/str(c)
    folder.mkdir()
    y={m:torch.from_numpy(np.fromfile(OUT/'train'/f'M{m}_{arm}_labels.f64','<f8').reshape(512,4)) for m in (2,4)}
    theta=initial(c)
    deposited(folder/'theta0.f32',theta,False)
    deposited(folder/'init.bin',quant(theta),False)
    first=np.zeros(P,'<f8')
    second=first.copy()
    rows=[]
    with (folder/'gradients.f64').open('xb') as gradients,(folder/'logits.f64').open('xb') as predictions:
        for t in range(250):
            n,m=COURSE[t%4]
            arr=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
            w=arr
            if t>=200:
                hard=torch.clamp(torch.floor(arr.detach()*16.+.5),-128,127)/16.
                w=hard+(arr-arr.detach())
                assert np.array_equal(w.detach().numpy()*16,quant(theta))
            demo,q,av,geo=prepared[n,m]
            i=batch[t]
            logits=forward(bind(w),geo,demo.index_select(0,i),q.index_select(0,i),av.index_select(0,i),n)
            target=y[m].index_select(0,i)
            loss=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
            lu,ls,la=loss[:,0].mean(),loss[:,1].mean(),loss[:,2:].mean()
            total=lu+ls+.5*la
            assert bool(torch.isfinite(total))
            total.backward()
            g=arr.grad.numpy()
            logits.detach().numpy().astype('<f8',copy=False).tofile(predictions)
            g.astype('<f8',copy=False).tofile(gradients)
            success=((logits.detach()>0)==(target>0)).double()
            acc=[success[:,0].mean().item(),success[:,1].mean().item(),success[:,2:].mean().item()]
            info=update(theta,first,second,g,t+1)
            rows.append(log_row(t,[lu.item(),ls.item(),la.item()],acc,info,theta))
            if (t+1)%50==0 and c==0:
                print(arm,'cluster 0 finished',t+1,'/250',flush=True)
    save(folder/'train_log.csv',csv_text(LOG_COLUMNS,rows))
    for file,arr in [('theta250.f32',theta),('final.bin',quant(theta)),('adam_m.f64',first),('adam_v.f64',second)]:
        deposited(folder/file,arr,False)

def paired_training():
    root=OUT/'train'
    cores=sorted(os.sched_getaffinity(0))
    assert 12<=len(cores)<=16
    prepared=inputs()
    batch=torch.tensor(np.fromfile(root/'batches.bin','<u2').astype('int64').reshape(250,16),dtype=torch.long)
    pids={}
    t0=time.monotonic()
    try:
        for arm in (SH,IN):
            (root/arm).mkdir()
            for c in range(6):
                cpu=cores[len(pids)]
                pid=os.fork()
                if not pid:
                    try:
                        os.sched_setaffinity(0,{cpu})
                        torch.set_num_threads(1)
                        train(arm,c,prepared,batch)
                        os._exit(0)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                pids[pid]=(arm,c)
        while pids:
            pid,status=os.wait()
            job=pids.pop(pid)
            assert os.waitstatus_to_exitcode(status)==0,(job,status)
            print(job,'frozen at step 250, elapsed %.3f s'%(time.monotonic()-t0),flush=True)
    finally:
        for p in pids:
            try:os.kill(p,signal.SIGKILL)
            except ProcessLookupError:pass
        for p in pids:os.waitpid(p,0)

if __name__=='__main__':
    assert os.getpriority(os.PRIO_PROCESS,0)==19 and os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==['--parity']:parity(OUT/'preflight')
    else:
        assert sys.argv[1:]==['--train'] and (OUT/'preflight/receipt.json').exists()
        paired_training()

