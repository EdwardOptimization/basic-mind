import json,torch as t,numpy as np
from torch import nn
from quad_env import Quad
from train_base import Net
t.set_num_threads(1)
class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(46,48,batch_first=True)
        self.out=nn.Linear(48,6)
    def forward(self,x,h=None):
        y,h=self.gru(x,h)
        return self.out(y),h
@t.no_grad()
def evaluate(seed,net=None,hist=None,inj=False):
    q=Quad(seed)
    o=q.reset()
    rng=np.random.default_rng(4000+seed)
    h=None
    rows=[]
    for _ in range(1500):
        x=t.tensor(o+rng.normal(0,.002,38),dtype=t.float32)
        if net is None:u=np.zeros(8)
        else:
            if net.enc is not None:
                if hist is None:z=net.enc(t.tensor(q.id,dtype=t.float32))
                else:
                    z,h=hist(t.cat([x,t.tensor(q.prev,dtype=t.float32)])[None,None],h)
                x=t.cat([x,z.flatten()])
            u=net.actor(x).tanh().numpy()
        o,v,c=q.step(u,inj,audit=True)
        rows.append([1000*v,c,o[24]>=.8,q.pen*1000])
    v,c,r,p=np.array(rows).T
    return dict(mm_s=v.mean(),captures=int(c.sum()),upright=r.mean(),peak_mm=p.max())
def load(i,k):
    n=Net(i)
    n.load_state_dict(t.load(f'raw/ppo{i}_{k}.pt',map_location='cpu',weights_only=True))
    return n.eval()
def select(i):
    rows=[]
    for k in range(300,581,20):
        net=load(i,k)
        pair=[evaluate(s,net) for s in (1,2)]
        rows.append((min(min(r['mm_s']/120,r['captures']/4 if not i else 10) if r['upright']>=.95 and r['peak_mm']<26 else -1 for r in pair),k,pair))
    json.dump(rows,open(f'results/selection{i}.json','w'),indent=2)
    return max(rows)
def distill(net):
    t.manual_seed(745)
    model=History()
    opt=t.optim.Adam(model.parameters(),lr=.003)
    X=[];Y=[];losses=[]
    for epoch in range(5):
        for j in range(64):
            q=Quad(60000+epoch*64+j)
            o=q.reset(j%4!=0)
            h=None
            with t.no_grad():
                target=net.enc(t.tensor(q.id,dtype=t.float32))
                seq=[]
                for _ in range(256):
                    x=t.tensor(o)+.002*t.randn(38)
                    inp=t.cat([x,t.tensor(q.prev,dtype=t.float32)])
                    seq.append(inp)
                    z,h=model(inp[None,None],h)
                    a=net.actor(t.cat([x,z.flatten() if epoch else target])).tanh()
                    o,_,_=q.step(a.numpy())
                    if o[24]<.45:break
                if len(seq)==256:X.append(t.stack(seq));Y.append(target)
        x,y=t.stack(X),t.stack(Y)
        for _ in range(10):
            for b in t.randperm(len(x)).split(32):
                loss=(model(x[b])[0]-y[b,None]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        losses.append(loss.item())
    t.save(dict(policy=net.state_dict(),history=model.state_dict(),losses=losses),'raw/static_rma.pt')
    return model
if __name__=='__main__':
    report={}
    for i,name in enumerate(['innate','teacher']):
        score,k,pair=select(i)
        print(name,k,pair,flush=True)
        report[name]=pair
        report[name+'_checkpoint']=k
        if i==0:t.save(load(i,k).state_dict(),'raw/innate_base.pt')
    n=load(1,k)
    h=distill(n)
    for name,a,b,c in [('rma',n,h,False),('rma_injured',n,h,True),('passive',None,None,False)]:
        report[name]=[evaluate(s,a,b,c) for s in (1,2)]
    def healthy(r,v):return r['mm_s']>=v and r['upright']>=.95
    checks=[]
    for j in (0,1):
        a,b,c,d,e=[report[key][j] for key in ('innate','teacher','rma','rma_injured','passive')]
        checks.append(dict(innate=healthy(a,120) and a['captures']>=4,teacher=healthy(b,120),rma=healthy(c,100),drop=d['mm_s']<=.5*c['mm_s'],passive=abs(e['mm_s'])<1 and not e['captures'],penetration=max(x['peak_mm'] for x in [a,b,c,d,e])<26))
    report.update(seeds=[1,2],checks=checks,base_pass=all(all(x.values()) for x in checks))
    json.dump(report,open('results/base_gate.json','w'),indent=2,default=bool)
    print(checks)
