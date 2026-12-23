import runtime
import numpy as np, json, time, csv, subprocess
from pathlib import Path
from datetime import datetime, timezone


live=np.delete(np.arange(71),[33,48,49,50,51,53,55])
def pack(d):
    x=np.ascontiguousarray(d[...,live],dtype=np.float32)
    assert x.shape[-1]*x.itemsize==256
    return x
def expand(x):
    y=np.zeros((*x.shape[:-1],72),'f')
    y[...,live]=x
    return y

def utc():
    return datetime.now(timezone.utc).isoformat()


def ranks(y):
    _, j, n = np.unique(y, return_inverse=True, return_counts=True)
    return (np.cumsum(n)[j] - (n[j] + 1) / 2) / 1023 - 0.5


class PGPE:
    def __init__(self):
        from anchor import anchor
        self.rng=[np.random.default_rng(186000+r) for r in range(2)]
        self.mean=np.zeros((4,2,72))
        for r,rng in enumerate(self.rng):
            self.mean[:2,r,live]=rng.normal(0,.35,64)
        self.mean[2:]=expand(anchor())
        self.sigma=np.full((4,2,64),.35)
        self.sigma[2:]=.12
        self.m = self.mean * 0
        self.v = self.mean * 0
        self.best = np.full((4, 2), -np.inf)
        self.origin = np.zeros((4, 2, 2), int)
        self.panel = np.zeros((4, 2, 4, 72), "f")

    def draw(self, g):
        self.z=np.stack([r.normal(size=(512,64)) for r in self.rng])
        eps=self.sigma[:,:,None]*self.z
        self.dna=expand((self.mean[:,:,None,live]+np.concatenate([eps,-eps],axis=2)).astype('f'))
        return self.dna

    def update(self,g,scores):
        grad=np.zeros_like(self.mean)
        for a,r in np.ndindex(4,2):
            y=scores[a,r]
            i=y.argmax()
            rank=ranks(y)
            grad[a,r,live]=(rank[:512]-rank[512:])@self.z[r]/1024
            # Sehnke et al. (2010), eq. 14, standardized batch fitness
            pair=(y[:512]+y[512:])*.5
            advantage=(pair-y.mean())/max(y.std(),1e-12)
            sig=self.sigma[a,r]
            delta=sig*(advantage@(self.z[r]**2-1)/512)
            self.sigma[a,r]=np.clip(sig+.4*delta, *((.08,.55) if a<2 else (.04,.35)))
            if g>=51 and y[i]>self.best[a,r]:
                self.panel[a, r, 3] = self.dna[a, r, i]
                self.best[a, r] = y[i]
                self.origin[a, r] = g, i
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad**2
        self.mean += (
            0.08 * self.m / (1 - 0.9**g) / (np.sqrt(self.v / (1 - 0.999**g)) + 1e-8)
        )
        if g in [50, 70, 90]:
            self.panel[:, :, (g-50) // 20] = self.mean



def fitness(hist):
    u,k1,k2=hist[...,0],hist[...,4],hist[...,8]
    return (u**3*(.30*k1+.70*k2)).mean(0)
