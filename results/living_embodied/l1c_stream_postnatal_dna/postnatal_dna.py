import numpy as np

class Detector:
    def __init__(self,act_dim):
        self.score=np.zeros(act_dim)
        self.active=False
        self.quiet=0
    def detect(self,err,command):
        evidence=-err*np.sign(command)
        self.score=.85*self.score+.15*evidence
        self.quiet=self.quiet+1 if np.mean(evidence)<.08 else 0
        if self.quiet>=5:
            self.active=False
            self.score*=0
        elif self.score.max()>.20 and np.mean(evidence)>.07:
            self.active=True
        return self.active

class Stream(Detector):
    def __init__(self,obs_dim,trunk_dim,act_dim,p):
        super().__init__(act_dim)
        self.p=p
        self.W=np.zeros((act_dim,act_dim+trunk_dim+1))
        self.h=np.zeros((3,*self.W.shape))
        self.H=np.zeros((act_dim,act_dim))
        self.v=np.zeros(trunk_dim)
        self.ev=self.v.copy()
        self.steps=0
    def features(self,z,h):
        return np.concatenate((z,.025*h,[.3]))
    def update(self,x,xi,res,u,reward,h,hn):
        self.steps+=1
        phi=h/np.sqrt(h.size)
        td=reward+ .96*self.v@(hn/np.sqrt(h.size))-self.v@phi
        self.ev=.8*self.ev+phi
        self.v+=.02*td*self.ev
        residual=res-self.H@u
        self.H+=.012*np.outer(residual,u)
        confidence=np.maximum(self.score,-np.diag(self.H)) + .02*np.tanh(-residual*u)
        c=np.clip((confidence-.125)*12,0,1)
        # Local output error for the polarity inverse model
        e=-2*x[:u.size]*c-self.W@x
        a,b,d=self.h
        X=x[None,:]
        E=e[:,None]
        Z=xi[:,None]
        mod=min(1.,self.score.max()*4)
        a*=.85
        a+=Z*X
        b*=.97
        b+=.03*X*E
        d+=.001
        if self.p is None:
            dw=.002*td*a+.018*X*E
        else:
            A,B,C=np.split(self.p,[160,180])
            # separable basis on six broadcast inputs and local states
            f=np.stack(np.broadcast_arrays(X,Z,E,c[:,None],td,mod,a,b),axis=-1)
            y=np.tanh(f@A.reshape(8,20)+B)@C.reshape(20,3)
            k,l,m=np.moveaxis(np.tanh(y),-1,0)
            a+=.01*k*Z*X
            b+=.003*l*X*E
            d+=.0003*m
            dw=.012*(1+.9*k)*X*E+.003*(1+l)*td*a+.002*m*b
        self.W+=dw/(1+d)
        return td
