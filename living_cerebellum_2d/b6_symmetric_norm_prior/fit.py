from prior import *
from soup_env import sim,matrices
import sys
def fit(seed,k,data,steps):
    t.manual_seed(seed)
    net=model(k)
    opt=t.optim.Adam(net.parameters(),lr=.003)
    gen=t.Generator(device=D).manual_seed(seed)
    log=[]
    for i in range(steps):
        S,U,A=data[i%(4 if k==3 else 3)]
        j=t.randint(U.shape[1],(96,),generator=gen,device=D)
        start=t.randint(len(U)-15,(96,),generator=gen,device=D)
        times=start+t.arange(17,device=D)[:,None]
        s=S[times,j]
        a=U[times[:-1],j]
        z=t.zeros_like(s[:-1])
        p,r=net(s[:-1],a,z,A)
        post=(times[:-1]>=len(U)//2)&(times[:-1]<len(U)//2+16)&(j<U.shape[1]//2)
        loss=((p-s[1:]).square().mean((-1,-2))*(1+post.float())).mean()+.1*fn.binary_cross_entropy_with_logits(r,(reflex(s[1:])>=.5).float())
        x=p[::4]
        for m in range(1,4): x,_=net(x,a[m::4],z[::4],A)
        loss=loss+.075*(x-s[4::4]).square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        log.append(loss.detach())
    return net,t.stack(log).tolist()

def run(dev):
    if not dev:
        cfg=json.load(open('frozen.json'))
        assert all(sha(p)==h for p,h in cfg['sha'].items())
    for seed in ([1,2] if dev else seeds):
        data=[]
        for j,n in enumerate([2,3,4,4]):
            p=fork if j==3 else list(range(-1,n-1))
            data.append(sim(seed*100+j+2,n,384,128,'train',p)[:3])
            assert t.equal(data[-1][2],matrices(p)[0])
        for k in [1,2,3]:
            path=Path(f'raw/fit{seed}_{k}.json')
            if path.exists():continue
            net,log=fit(seed,k,data,96 if dev else 480)
            print(seed,k,count(net),log[0],log[-1],flush=True)
            if not dev:t.save(net.state_dict(),weight(seed,k))
            path.write_text(json.dumps(dict(loss=log,count=count(net),peak=t.cuda.max_memory_reserved(),hash=None if dev else sha(weight(seed,k)),lock=None if dev else sha('frozen.json')),allow_nan=False))
if __name__=='__main__':run(sys.argv[1]=='dev')
