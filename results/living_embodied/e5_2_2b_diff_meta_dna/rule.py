import numpy as np
import torch as t
import torch.nn.functional as fn
E3='../e3_scale500k_multimorph/raw/evo_dna_500k.npz'
def initial():
    rng=np.random.default_rng(1001)
    def mat(o,i,gain):
        return rng.normal(0,gain/np.sqrt(i),o*i)
    # A, context, B, output, policy hidden + bias, policy output + bias
    core=np.r_[mat(16,5,1.4),mat(16,8,.55),mat(16,16,1.),mat(4,16,.65),
               mat(8,6,.6),np.zeros(8),mat(5,8,.2),np.zeros(5)]
    assert len(core)==629
    return np.r_[np.load(E3)['dna'][:21],core,np.zeros(12)].astype('f')
def split(theta):
    return [v.view(s) for v,s in zip(theta.split([80,128,256,64,48,8,40,5]),
                  [(16,5),(16,8),(16,16),(4,16),(8,6),(8,),(5,8),(5,)])]
def soft(x):return x*t.rsqrt(1+x*x)
def head(p,g,c,l,k,mu,fast,var,cell,count):
    rms=(1.e-12+cell[...,0].square().mean((1,2))).sqrt()
    surprise=soft(.15*(l+k*g[3]))
    m=soft(4*mu)
    a=t.stack([soft(l*.15),soft(k*.15),m,soft(4*fast),soft(4*t.sqrt(var+1.e-8)),rms],-1)
    h=soft(fn.linear(a,p[4],p[5]))
    o=soft(fn.linear(h,p[6],p[7])).unbind(-1)
    raw=(g[4]*surprise+g[5]+g[6]*m+c[1]+.45*o[0])*t.exp(c[2])
    proposal=raw.clamp(0,1)
    gate=proposal*(count>=12)
    sigma=(g[7]+g[8]*m+g[9]*surprise+c[3]+.85*o[1]).clamp(-5,-.35).exp()
    rho=(-(g[10]+g[11]*m+g[12]*surprise+c[4]+o[2]).clamp(-5,-.4).exp()).exp()
    lr=(c[0]+o[3]).exp()
    trace=(g[20]*(c[10]+o[4]).exp()).clamp(.005,.8)
    return gate,sigma,rho,lr,trace,proposal
def walsh(device):
    j=t.arange(16,device=device)
    signs=t.stack([1-2*((j>>i)&1) for i in range(4)]).float()
    return t.cat([signs,signs.prod(0,keepdim=True)])
def action(g,c,wa,x,y,z,cell,ou,noise,ctrl,pure):
    gate,sigma,rho=ctrl[:3]
    a=x[:,-3:-1]@wa[:2]+g[13]*c[5].exp()*(z@wa[2:])
    v=fn.relu(a-a.topk(5).values[:,4:5])
    v=v*((g[14]*c[6].exp())*t.rsqrt(.05+v.square().sum(1,True)))
    base=y.tanh()
    f=t.cat([v[:,None].expand(-1,y.shape[1],-1),t.ones_like(y[:,:,None])*(g[15]*c[7].exp()),base[:,:,None]*(g[16]*c[8].exp())],2)
    read=cell[...,0]
    if not pure:
        r=rho[:,None,None]
        ou=t.where(gate[:,None,None]>0,r*ou+(1-r*r).sqrt()*noise,ou)
        read=read+sigma[:,None,None]*ou
    u=(y+gate[:,None]*(read*f).sum(-1)).tanh()
    return u,f,ou
def delta(p,a,context):
    h=soft(fn.linear(a,p[0]))*(1+.65*soft(fn.linear(context,p[1])))
    return soft(fn.linear(soft(fn.linear(h,p[2])),p[3]))
def learn(p,g,c,x,r,l,v,stats,cell,ou,elig,f,ctrl,scales):
    mu,fast,var=stats
    gate,sigma,rho,lr,trace=ctrl[:5]
    td=v-mu
    mu=mu+(g[17]*c[9].exp())*td
    fast=fast+.06*(v-fast)
    var=var+.03*(td.square()-var)
    active=gate[:,None,None]>0
    elig=t.where(active,elig+trace[:,None,None]*(ou-elig),elig)
    credit=td[:,None,None]*elig
    n=r.shape[-1]; b0=f.abs().clamp_max(1)
    rate=gate[:,None]*lr[:,None]*t.exp((g[18]*soft(4*mu[:,None])+g[19]*r).clamp(-3,2))
    common=t.stack([soft(4*v),soft(4*mu),soft(.15*l),sigma],1)
    context=t.cat([common[:,None,None].expand(-1,n,18,-1),r[:,:,None,None].expand(-1,-1,18,-1),
                   b0[...,None],soft(x[:,:2*n].abs().view(-1,2,n).transpose(1,2))[:,:,None].expand(-1,-1,18,-1)],-1)
    a=t.cat([credit[...,None]*3,cell*scales[0]],-1)
    out=delta(p,a,context)
    dw=.024*credit+.016*out[...,0]
    ds=(out[...,1:]-cell[...,1:])*scales[1]*c[11].exp()
    ch=t.cat([dw[...,None],ds],-1)*(rate[:,:,None]*b0)[...,None]
    return (cell+ch).clamp(-1.5,1.5),elig,(mu,fast,var)
def scales(device):return t.tensor([.045,.3,.3,.3],device=device),t.tensor([.12,.025,.005],device=device)
