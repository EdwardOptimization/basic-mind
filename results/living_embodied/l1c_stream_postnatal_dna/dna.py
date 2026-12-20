import torch as t

N = 229

def step(p,w,g,h,mod,lr):
    a,b,c,d=p.reshape(-1).split([128,16,80,5])
    o,u,v=h.unbind(-1)
    f=(1000*g.abs()).log1p()/6
    s=g.sign()*f
    x=t.stack([f,(5*g.abs()).tanh(),(5*o.abs()).tanh(),u.tanh(),v.tanh(),w.abs().tanh(),(1000*g*o).tanh(),mod.expand_as(g)],-1)
    y=(x@a.view(8,16)+b).tanh()@c.view(16,5)+d
    kg,kh,kw=y[...,:3].tanh().unbind(-1)
    alpha=y[...,3].sigmoid()
    e=y[...,4]
    # Shared fifth output drives two cascaded even memories
    gate=e.sigmoid()
    nxt=t.stack([o.lerp(s,alpha),u.lerp(e.tanh(),gate),v.lerp(u,gate)],-1)
    return w+lr*(kg*s+kh*o+kw*w*(10*g.abs()+10*o.abs()).tanh()),nxt
