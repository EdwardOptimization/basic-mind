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
        self.rng = [np.random.Generator(np.random.PCG64(60000 + r)) for r in range(2)]
        self.extra = [np.random.default_rng(61000+r) for r in range(2)]
        self.mean = np.zeros((4, 2, 72))
        for r, rng in enumerate(self.rng):
            core = rng.normal(0, .35, 60)
            self.mean[:,r,:56] = core[np.r_[0:52,56:60]]
            q, upper = np.linalg.qr(np.eye(2)+rng.normal(0,.6,(2,2)))
            q *= np.sign(np.diag(upper))
            if np.linalg.det(q)<0: q[:,1] *= -1
            win = np.clip(rng.normal(0,.30,(2,3)), -.85, .85)
            self.mean[:,r,56:60] = 2*np.arctanh(1.25*q.ravel()/2)
            self.mean[:,r,60:66] = 2*np.arctanh(win.ravel())
            self.mean[:,r,66:68] = .50
            rng.normal(0,.35)  # preserve R5b draw order
            extra=self.extra[r].normal(0,.35,3)
            self.mean[:,r,68:70]=extra[:2]
            self.mean[:,r,70]=0.
        self.mean[...,np.setdiff1d(np.arange(72),live)]=0
        self.m = self.mean * 0
        self.v = self.mean * 0
        self.best = np.full((4, 2), -np.inf)
        self.origin = np.zeros((4, 2, 2), int)
        self.panel = np.zeros((4, 2, 4, 72), "f")

    def draw(self, g):
        z = np.stack([r.normal(size=(512, 73)) for r in self.rng])
        z = np.concatenate([z, -z], axis=1)
        self.z = np.zeros((4, 2, 1024, 72))
        self.z[..., :68] = z[:, :, np.r_[0:52,56:72]]
        ex = np.stack([r.normal(size=(512,3)) for r in self.extra])
        self.z[:,:,:,68:70] = np.concatenate([ex,-ex],axis=1)[...,:2]
        self.z[...,70] = np.concatenate([ex,-ex],axis=1)[...,2]
        self.sigma = 0.35 - 0.25 * (g - 1) / 99
        self.dna = (self.mean[:, :, None] + self.sigma * self.z).astype("f")
        self.dna[...,70]=self.mean[:,:,None,70]+self.sigma/.35*self.z[...,70]
        self.dna=expand(pack(self.dna))
        return self.dna

    def update(self, g, scores):
        self.z[...,np.setdiff1d(np.arange(72),live)]=0
        grad = np.zeros_like(self.mean)
        for a, r in np.ndindex(4, 2):
            y = scores[a, r]
            i = y.argmax()
            grad[a, r] = ranks(y) @ self.z[a, r] / 1024
            if g >= 61 and y[i] > self.best[a, r]:
                self.panel[a, r, 3] = self.dna[a, r, i]
                self.best[a, r] = y[i]
                self.origin[a, r] = g, i
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad**2
        self.mean += (
            0.08 * self.m / (1 - 0.9**g) / (np.sqrt(self.v / (1 - 0.999**g)) + 1e-8)
        )
        if g in [70, 85, 100]:
            self.panel[:, :, (g-70) // 15] = self.mean



def fitness(hist):
    u,k1,k2,_=np.moveaxis(hist.astype('d'),-1,0)
    return (u**3*np.maximum(0,.25*k1+.75*k2)).mean(-1)

def main():
    from warm import construct, launch, batch, wp, ge
    subprocess.run(['sha256sum','-c','initial.sha256'],check=True)
    assert json.loads(Path('results/pre.json').read_text())['passed']
    assert json.loads(Path('results/coverage.json').read_text())['passed']
    assert all(x['passed'] for x in json.loads(Path('results/probe.json').read_text()).values())
    assert Path('results/force.log').read_text().count('force check')==2
    ge.init()
    assert 'RTX 5080' in wp.get_device().name
    pg=PGPE()
    eng=None
    with open('results/evolution.csv','x') as f:
        wr=csv.writer(f);wr.writerow('generation arm rep mean best U K_p1 K_p2 signed active theta seconds'.split())
        for g in range(1,101):
            args=batch(pg.draw(g),195,g)
            if eng is None:eng=construct(args)
            t=time.perf_counter()
            for e,arg in zip(eng,args):e.reset(*arg)
            wp.synchronize()
            launch(eng,g in [1,100],9750)
            values,audit=zip(*(e.collect(195,True) for e in eng))
            assert all(not e.brain.h.numpy()[9].any() for e in eng)
            hist=np.stack(values,axis=1).reshape(4,2,1024,2,4).astype('f')
            scores=fitness(hist)
            pg.update(g,scores)
            dt=time.perf_counter()-t
            np.savez_compressed(f'raw/gen{g:02d}.npz',hist=hist,mean=pg.mean,audit=audit,seconds=dt)
            for a,r in np.ndindex(4,2):
                y=scores[a,r]
                u,k1,k2,active=hist[a,r].astype('d').mean((0,1))
                wr.writerow([g,'ABCD'[a],r,y.mean(),y.max(),u,k1,k2,.25*k1+.75*k2,active,(.21+.19*np.tanh(2*np.tanh(.5*pg.dna[a,r,:,70]))).mean(),dt])
            f.flush()
            print(utc(),g,dt,scores.mean((1,2)),flush=True)
        np.savez_compressed('raw/panel.npz',dna=pack(pg.panel),origin=pg.origin)
if __name__=='__main__':main()
