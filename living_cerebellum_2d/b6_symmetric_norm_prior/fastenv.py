from soup_step import *
# Replay the exact second clean step, restoring its inputs in place.
class FastEnv(SoupEnv):
    def __init__(self,seed,n,B=24,T=240,fault="",copies=1,p=None):
        assert not fault
        self.it=stream.__wrapped__(copies,0,seed,n,B,T,p=p)
        self.graph=None
        self.index=0
        super().step(None)
    def inputs(self):
        v=self.it.gi_frame.f_locals
        return [v[k] for k in ('q','v','c','s','J','K','height')]+[self.s]
    def step(self,u):
        self.index+=1
        if self.index==1:return super().step(u).clone()
        if self.graph is None:
            self.cmd=u.contiguous().clone()
            self.graph=t.cuda.CUDAGraph()
            self.keep=self.inputs()
            with t.cuda.graph(self.graph,stream=t.cuda.current_stream()):
                super().step(self.cmd)
                for dst,x in zip(self.keep,self.inputs()):dst.copy_(x)
            self.act,self.energy=self.actions.pop(),self.E.pop()
        self.cmd.copy_(u)
        self.graph.replay()
        self.actions.append(self.act.clone())
        self.E.append(self.energy.clone())
        return self.s.clone()
